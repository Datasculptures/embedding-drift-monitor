"""Tests for edm.core.validation."""

import numpy as np
import pytest

from edm.core.validation import (
    ShapeMismatchError,
    ValidationReport,
    validate_embedding_pair,
)


def _make(rows: int, cols: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((rows, cols))


def test_valid_pair_same_dims() -> None:
    """Valid pair with identical dimensions returns a clean report."""
    a = _make(50, 16)
    b = _make(50, 16, seed=1)
    report = validate_embedding_pair(a, b)
    assert report.n_items == 50
    assert report.dim_a == 16
    assert report.dim_b == 16
    assert report.nan_count_a == 0
    assert report.nan_count_b == 0
    assert report.inf_count_a == 0
    assert report.inf_count_b == 0
    assert report.warnings == []


def test_valid_pair_differing_dims() -> None:
    """Different dimensionalities produce a warning but not an error."""
    a = _make(50, 300)
    b = _make(50, 768, seed=1)
    report = validate_embedding_pair(a, b)
    assert report.dim_a == 300
    assert report.dim_b == 768
    assert any("Dimensionality" in w for w in report.warnings)


def test_mismatched_row_counts_raises() -> None:
    """Different row counts raise ShapeMismatchError."""
    a = _make(50, 16)
    b = _make(40, 16)
    with pytest.raises(ShapeMismatchError, match="Row count mismatch"):
        validate_embedding_pair(a, b)


def test_non_2d_a_raises() -> None:
    """A 1D array for matrix A raises ValueError."""
    a = np.zeros(50)
    b = _make(50, 16)
    with pytest.raises(ValueError, match="2D"):
        validate_embedding_pair(a, b)


def test_non_2d_b_raises() -> None:
    """A 3D array for matrix B raises ValueError."""
    a = _make(50, 16)
    b = np.zeros((50, 16, 2))
    with pytest.raises(ValueError, match="2D"):
        validate_embedding_pair(a, b)


def test_nan_values_warn_not_error() -> None:
    """NaN values are counted and produce warnings but do not error."""
    a = _make(50, 16)
    a[0, 0] = np.nan
    a[1, 1] = np.nan
    b = _make(50, 16, seed=1)
    report = validate_embedding_pair(a, b)
    assert report.nan_count_a == 2
    assert report.nan_count_b == 0
    assert any("NaN" in w for w in report.warnings)


def test_inf_values_warn_not_error() -> None:
    """Inf values are counted and produce warnings but do not error."""
    a = _make(50, 16)
    b = _make(50, 16, seed=1)
    b[3, 5] = np.inf
    report = validate_embedding_pair(a, b)
    assert report.inf_count_b == 1
    assert any("Inf" in w for w in report.warnings)


def test_empty_a_raises() -> None:
    """An empty matrix A raises ValueError."""
    with pytest.raises(ValueError, match="empty"):
        validate_embedding_pair(np.zeros((0, 16)), _make(50, 16))


def test_empty_b_raises() -> None:
    """An empty matrix B raises ValueError."""
    with pytest.raises(ValueError, match="empty"):
        validate_embedding_pair(_make(50, 16), np.zeros((0, 16)))


def test_report_is_dataclass() -> None:
    """ValidationReport is a dataclass with expected fields."""
    a = _make(10, 4)
    b = _make(10, 4, seed=1)
    report = validate_embedding_pair(a, b)
    assert isinstance(report, ValidationReport)
    assert isinstance(report.warnings, list)
