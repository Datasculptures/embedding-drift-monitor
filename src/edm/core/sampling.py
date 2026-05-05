"""Deterministic stratified sampling for pairwise distance metrics on large corpora."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True)
class SamplingResult:
    """Result of deterministic pair sampling for pairwise distance computation.

    Attributes:
        idx_i: Row indices for the first element of each pair. Shape (n_sampled,).
        idx_j: Row indices for the second element of each pair. Shape (n_sampled,).
            Always idx_i[k] < idx_j[k] for all k.
        n_items: Total number of items in the corpus.
        n_sampled: Actual number of pairs sampled.
        was_truncated: True if n_possible > max_pairs and sampling was applied.
    """

    idx_i: npt.NDArray[Any]
    idx_j: npt.NDArray[Any]
    n_items: int
    n_sampled: int
    was_truncated: bool


def sample_indices(
    n_items: int,
    max_pairs: int = 5000,
    seed: int = 0,
) -> SamplingResult:
    """Sample unique item pairs deterministically for pairwise distance computation.

    For corpora where the number of unique pairs exceeds max_pairs, draws a
    random sample using Fisher-Yates partial selection on the flat upper-triangle
    index space. Pairs are returned in sorted order for determinism.

    Args:
        n_items: Number of items in the corpus. Must be >= 2.
        max_pairs: Maximum number of pairs to sample. Must be >= 1.
        seed: RNG seed for reproducibility.

    Returns:
        SamplingResult with sampled pair indices.

    Raises:
        ValueError: If n_items < 2 or max_pairs < 1.
    """
    if n_items < 2:
        raise ValueError(f"n_items must be >= 2; got {n_items}.")
    if max_pairs < 1:
        raise ValueError(f"max_pairs must be >= 1; got {max_pairs}.")

    n_possible = n_items * (n_items - 1) // 2
    was_truncated = n_possible > max_pairs
    n_to_sample = min(max_pairs, n_possible)

    if not was_truncated:
        idx_i, idx_j = np.triu_indices(n_items, k=1)
    else:
        rng = np.random.default_rng(seed)
        flat = rng.choice(n_possible, size=n_to_sample, replace=False)
        flat.sort()
        idx_i, idx_j = _flat_to_triu(n_items, flat)

    return SamplingResult(
        idx_i=np.asarray(idx_i, dtype=np.intp),
        idx_j=np.asarray(idx_j, dtype=np.intp),
        n_items=n_items,
        n_sampled=n_to_sample,
        was_truncated=was_truncated,
    )


def estimate_pairwise_memory(n_items: int, itemsize: int = 8) -> int:
    """Estimate memory in bytes for a full upper-triangular pairwise distance array.

    Args:
        n_items: Number of items in the corpus.
        itemsize: Bytes per element (default 8 for float64).

    Returns:
        Estimated memory in bytes for n_items*(n_items-1)/2 distances.
    """
    n_pairs = n_items * (n_items - 1) // 2
    return n_pairs * itemsize


_Triu = tuple[npt.NDArray[Any], npt.NDArray[Any]]


def _flat_to_triu(n: int, flat_indices: npt.NDArray[Any]) -> _Triu:
    """Convert flat upper-triangle indices to (row, col) pairs with row < col.

    For an n×n matrix upper triangle (k=1), the flat index k maps to the k-th
    pair in row-major order: (0,1), (0,2), ..., (0,n-1), (1,2), ..., (n-2,n-1).

    Formula derived from cumulative row offsets:
        f(i) = i*(2n - i - 1) / 2
        i = floor((2n - 1 - sqrt((2n-1)^2 - 8k)) / 2)
        j = k - f(i) + i + 1

    Args:
        n: Matrix size.
        flat_indices: Array of flat upper-triangle indices. Must be sorted.

    Returns:
        Tuple of (row_indices, col_indices), both int64 arrays.
    """
    k = flat_indices.astype(np.float64)
    discriminant = (2.0 * n - 1.0) ** 2 - 8.0 * k
    row = np.floor((2.0 * n - 1.0 - np.sqrt(discriminant)) / 2.0).astype(np.int64)
    f_row = row * (2 * n - row - 1) // 2
    col = (flat_indices.astype(np.int64) - f_row + row + 1).astype(np.int64)
    return row, col
