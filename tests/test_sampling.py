"""Tests for edm.core.sampling."""

import numpy as np
import pytest

from edm.core.sampling import (
    SamplingResult,
    estimate_pairwise_memory,
    sample_indices,
)

# ---------------------------------------------------------------------------
# Basic correctness
# ---------------------------------------------------------------------------


def test_returns_sampling_result() -> None:
    """Return type is SamplingResult."""
    result = sample_indices(10, max_pairs=20)
    assert isinstance(result, SamplingResult)


def test_output_shape_matches_n_sampled() -> None:
    """idx_i and idx_j have the same length as n_sampled."""
    result = sample_indices(50, max_pairs=100)
    assert len(result.idx_i) == result.n_sampled
    assert len(result.idx_j) == result.n_sampled


def test_all_pairs_when_small() -> None:
    """When n_possible <= max_pairs, all pairs are returned and was_truncated is False."""
    n = 5  # n_possible = 5*4/2 = 10
    result = sample_indices(n, max_pairs=100)
    assert result.was_truncated is False
    assert result.n_sampled == 10
    assert result.n_items == n


def test_truncated_when_large() -> None:
    """When n_possible > max_pairs, sampling is applied and was_truncated is True."""
    result = sample_indices(200, max_pairs=50)
    assert result.was_truncated is True
    assert result.n_sampled == 50


def test_no_self_pairs() -> None:
    """No pair has idx_i == idx_j."""
    result = sample_indices(100, max_pairs=500)
    assert (result.idx_i != result.idx_j).all()


def test_i_less_than_j() -> None:
    """All pairs satisfy idx_i < idx_j."""
    result = sample_indices(100, max_pairs=500)
    assert (result.idx_i < result.idx_j).all()


def test_indices_in_range() -> None:
    """All indices are within [0, n_items)."""
    n = 30
    result = sample_indices(n, max_pairs=200)
    assert (result.idx_i >= 0).all()
    assert (result.idx_j < n).all()


def test_all_pairs_unique() -> None:
    """No duplicate pairs (i, j) in the result."""
    result = sample_indices(50, max_pairs=1000)
    pairs = set(zip(result.idx_i.tolist(), result.idx_j.tolist(), strict=True))
    assert len(pairs) == result.n_sampled


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_deterministic_same_seed() -> None:
    """Same seed produces bit-identical results."""
    r1 = sample_indices(200, max_pairs=100, seed=42)
    r2 = sample_indices(200, max_pairs=100, seed=42)
    np.testing.assert_array_equal(r1.idx_i, r2.idx_i)
    np.testing.assert_array_equal(r1.idx_j, r2.idx_j)


def test_different_seeds_differ() -> None:
    """Different seeds produce different samplings (with overwhelming probability)."""
    r1 = sample_indices(500, max_pairs=50, seed=0)
    r2 = sample_indices(500, max_pairs=50, seed=99)
    assert not np.array_equal(r1.idx_i, r2.idx_i)


# ---------------------------------------------------------------------------
# Edge cases and validation
# ---------------------------------------------------------------------------


def test_n_items_too_small_raises() -> None:
    """n_items < 2 raises ValueError."""
    with pytest.raises(ValueError, match="n_items must be >= 2"):
        sample_indices(1)


def test_max_pairs_zero_raises() -> None:
    """max_pairs < 1 raises ValueError."""
    with pytest.raises(ValueError, match="max_pairs must be >= 1"):
        sample_indices(10, max_pairs=0)


def test_exactly_two_items() -> None:
    """n_items=2 produces exactly one pair."""
    result = sample_indices(2, max_pairs=100)
    assert result.n_sampled == 1
    assert result.idx_i[0] == 0
    assert result.idx_j[0] == 1


def test_max_pairs_equals_n_possible() -> None:
    """max_pairs == n_possible returns all pairs without truncation."""
    n = 6  # n_possible = 15
    result = sample_indices(n, max_pairs=15)
    assert result.was_truncated is False
    assert result.n_sampled == 15


def test_max_pairs_one_less_than_n_possible() -> None:
    """max_pairs == n_possible - 1 triggers truncation."""
    n = 6  # n_possible = 15
    result = sample_indices(n, max_pairs=14)
    assert result.was_truncated is True
    assert result.n_sampled == 14


# ---------------------------------------------------------------------------
# Flat-to-triu correctness (via all-pairs comparison)
# ---------------------------------------------------------------------------


def test_flat_triu_matches_numpy_triu_indices() -> None:
    """Sampled all-pairs result matches np.triu_indices for small n."""
    for n in range(2, 12):
        result = sample_indices(n, max_pairs=n * n)
        expected_i, expected_j = np.triu_indices(n, k=1)
        np.testing.assert_array_equal(result.idx_i, expected_i)
        np.testing.assert_array_equal(result.idx_j, expected_j)


# ---------------------------------------------------------------------------
# estimate_pairwise_memory
# ---------------------------------------------------------------------------


def test_estimate_memory_zero_items() -> None:
    """estimate_pairwise_memory(0) returns 0."""
    assert estimate_pairwise_memory(0) == 0


def test_estimate_memory_formula() -> None:
    """estimate_pairwise_memory returns n*(n-1)/2 * itemsize."""
    n = 100
    assert estimate_pairwise_memory(n, itemsize=4) == n * (n - 1) // 2 * 4
    assert estimate_pairwise_memory(n, itemsize=8) == n * (n - 1) // 2 * 8


def test_estimate_memory_default_itemsize() -> None:
    """Default itemsize is 8 (float64)."""
    n = 50
    expected = n * (n - 1) // 2 * 8
    assert estimate_pairwise_memory(n) == expected
