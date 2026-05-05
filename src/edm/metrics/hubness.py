"""Hubness shift metric: N_k hub correlation between reference and candidate spaces."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy import stats

from edm.core.knn import KNNResult


@dataclass(frozen=True)
class HubnessMetrics:
    """Hubness shift between two embedding spaces.

    Hubness is the tendency of high-dimensional spaces to produce "hub" points
    that appear as nearest neighbours of many other points. A high correlation
    between N_k distributions indicates the same items remain hubs (or non-hubs)
    across the two spaces.

    Attributes:
        hubness_correlation: Spearman rank correlation between the N_k distributions
            of the reference and candidate spaces. Range −1 to 1; 1 = same hub
            structure, 0 = no relationship.
        hubness_pvalue: Two-sided p-value for the Spearman correlation.
            NaN when fewer than 3 items (degenerate input).
        nk_a: N_k counts for the reference space. Shape (n_items,).
            nk_a[i] = number of times item i appears in any other item's k-NN list.
        nk_b: N_k counts for the candidate space. Shape (n_items,).
        k: The neighbourhood size used.
        skewness_a: Skewness of the N_k distribution in the reference space.
            Hub-rich spaces typically have high positive skewness.
        skewness_b: Skewness of the N_k distribution in the candidate space.
    """

    hubness_correlation: float
    hubness_pvalue: float
    nk_a: npt.NDArray[Any]
    nk_b: npt.NDArray[Any]
    k: int
    skewness_a: float
    skewness_b: float


def _compute_nk(knn: KNNResult) -> npt.NDArray[Any]:
    """Count how many times each item appears as a nearest neighbour.

    Args:
        knn: KNNResult with indices of shape (n_items, k).

    Returns:
        Integer array of shape (n_items,) where entry i is the number of
        times item i appears in any row of knn.indices.
    """
    n_items = knn.indices.shape[0]
    flat = knn.indices.ravel()
    return np.bincount(flat, minlength=n_items)


def compute_hubness_shift(
    knn_a: KNNResult,
    knn_b: KNNResult,
) -> HubnessMetrics:
    """Compute hubness shift between two embedding spaces via N_k Spearman correlation.

    Computes the N_k distribution (hub count per item) for each space using the
    provided k-NN results, then measures how similar the two distributions are
    using Spearman rank correlation.

    Both KNNResult inputs must have the same k and the same number of items.

    Args:
        knn_a: k-NN result for the reference embedding space.
        knn_b: k-NN result for the candidate embedding space.

    Returns:
        HubnessMetrics with Spearman correlation, p-value, N_k arrays, and skewness.

    Raises:
        ValueError: If knn_a and knn_b have different k values or item counts.
    """
    if knn_a.k != knn_b.k:
        raise ValueError(
            f"knn_a.k={knn_a.k} and knn_b.k={knn_b.k} must match."
        )
    n_a = knn_a.indices.shape[0]
    n_b = knn_b.indices.shape[0]
    if n_a != n_b:
        raise ValueError(
            f"knn_a has {n_a} items but knn_b has {n_b}; they must match."
        )

    nk_a = _compute_nk(knn_a)
    nk_b = _compute_nk(knn_b)

    skewness_a = float(stats.skew(nk_a))
    skewness_b = float(stats.skew(nk_b))

    if n_a < 3:
        correlation = float(np.nan)
        pvalue = float(np.nan)
    else:
        result = stats.spearmanr(nk_a, nk_b)
        correlation = float(result.statistic)
        pvalue = float(result.pvalue)

    return HubnessMetrics(
        hubness_correlation=correlation,
        hubness_pvalue=pvalue,
        nk_a=nk_a,
        nk_b=nk_b,
        k=knn_a.k,
        skewness_a=skewness_a,
        skewness_b=skewness_b,
    )
