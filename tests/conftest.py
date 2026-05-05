"""Shared fixtures for EDM tests."""

import numpy as np
import pytest


@pytest.fixture
def small_embeddings() -> np.ndarray:
    """A small deterministic embedding matrix for unit tests."""
    rng = np.random.default_rng(seed=42)
    return rng.standard_normal((100, 16)).astype(np.float64)


@pytest.fixture
def small_embeddings_perturbed(small_embeddings: np.ndarray) -> np.ndarray:
    """The small embeddings with light Gaussian noise added."""
    rng = np.random.default_rng(seed=43)
    noise = rng.standard_normal(small_embeddings.shape) * 0.01
    return small_embeddings + noise


@pytest.fixture
def small_embeddings_scrambled(small_embeddings: np.ndarray) -> np.ndarray:
    """The small embeddings with rows in a different random order."""
    rng = np.random.default_rng(seed=44)
    perm = rng.permutation(small_embeddings.shape[0])
    return small_embeddings[perm]
