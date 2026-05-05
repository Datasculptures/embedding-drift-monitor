"""Tests for edm.analysis.drift_regions."""

import numpy as np
import pytest

from edm.analysis.drift_regions import (
    DriftRegionAnalysis,
    compute_drift_regions,
)
from edm.analysis.severity import DEFAULT_THRESHOLDS, Severity
from edm.core.knn import compute_knn
from edm.metrics.neighborhood import NeighborhoodMetrics, compute_neighborhood_metrics

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_nm(n: int = 100, k: int = 10, seed_a: int = 0, seed_b: int = 1) -> NeighborhoodMetrics:
    """Compute real NeighborhoodMetrics from two random embedding matrices."""
    rng = np.random.default_rng(seed_a)
    a = rng.standard_normal((n, 16)).astype(np.float32)
    rng2 = np.random.default_rng(seed_b)
    b = rng2.standard_normal((n, 16)).astype(np.float32)
    return compute_neighborhood_metrics(compute_knn(a, k=k), compute_knn(b, k=k))


def _make_nm_identical(n: int = 100, k: int = 10) -> NeighborhoodMetrics:
    """NeighborhoodMetrics for identical embeddings (perfect stability)."""
    rng = np.random.default_rng(0)
    a = rng.standard_normal((n, 16)).astype(np.float32)
    return compute_neighborhood_metrics(compute_knn(a, k=k), compute_knn(a, k=k))


def _labels_ab(n: int = 100) -> np.ndarray:  # type: ignore[type-arg]
    """First 50 items labelled 'A', last 50 'B'."""
    labels = np.empty(n, dtype=object)
    labels[:n // 2] = "A"
    labels[n // 2:] = "B"
    return labels


# ---------------------------------------------------------------------------
# compute_drift_regions — basic
# ---------------------------------------------------------------------------


def test_two_regions_computed(tmp_path: None) -> None:
    """Two-region case: both regions are present in the result."""
    nm = _make_nm()
    labels = _labels_ab()
    result = compute_drift_regions(labels, nm, DEFAULT_THRESHOLDS, primary_k=10)
    assert isinstance(result, DriftRegionAnalysis)
    assert result.n_regions == 2
    assert {r.label for r in result.regions} == {"A", "B"}


def test_region_n_items(tmp_path: None) -> None:
    """Each region's n_items matches the number of items with that label."""
    nm = _make_nm()
    labels = _labels_ab()
    result = compute_drift_regions(labels, nm, DEFAULT_THRESHOLDS, primary_k=10)
    for r in result.regions:
        assert r.n_items == 50


def test_identical_embeddings_low_severity() -> None:
    """Identical embedding spaces → all regions are LOW severity."""
    nm = _make_nm_identical()
    labels = _labels_ab()
    result = compute_drift_regions(labels, nm, DEFAULT_THRESHOLDS, primary_k=10)
    for r in result.regions:
        assert r.severity == Severity.LOW


def test_identical_embeddings_jaccard_one() -> None:
    """Identical embeddings → jaccard_mean ≈ 1.0 for each region."""
    nm = _make_nm_identical()
    labels = _labels_ab()
    result = compute_drift_regions(labels, nm, DEFAULT_THRESHOLDS, primary_k=10)
    for r in result.regions:
        assert r.jaccard_mean == pytest.approx(1.0, abs=1e-9)


def test_regions_sorted_by_severity_descending() -> None:
    """Regions are sorted: worst severity first."""
    nm = _make_nm()
    labels = _labels_ab()
    result = compute_drift_regions(labels, nm, DEFAULT_THRESHOLDS, primary_k=10)
    sev_order = [Severity.LOW, Severity.MODERATE, Severity.HIGH, Severity.CRITICAL]
    ranks = [sev_order.index(r.severity) for r in result.regions]
    assert ranks == sorted(ranks, reverse=True)


def test_n_affected_counts_non_low() -> None:
    """n_affected counts regions with severity > LOW."""
    nm = _make_nm_identical()
    labels = _labels_ab()
    result = compute_drift_regions(labels, nm, DEFAULT_THRESHOLDS, primary_k=10)
    assert result.n_affected == sum(
        1 for r in result.regions if r.severity != Severity.LOW
    )


def test_most_affected_label_none_when_all_low() -> None:
    """most_affected_label is None when all regions are LOW."""
    nm = _make_nm_identical()
    labels = _labels_ab()
    result = compute_drift_regions(labels, nm, DEFAULT_THRESHOLDS, primary_k=10)
    assert result.n_affected == 0
    assert result.most_affected_label is None


def test_most_affected_label_set_when_affected() -> None:
    """most_affected_label is set to the worst region label when present."""
    nm = _make_nm(seed_a=0, seed_b=99)
    labels = _labels_ab()
    result = compute_drift_regions(labels, nm, DEFAULT_THRESHOLDS, primary_k=10)
    if result.n_affected > 0:
        assert result.most_affected_label == result.regions[0].label


def test_primary_k_stored() -> None:
    """primary_k is stored in the result."""
    nm = _make_nm()
    labels = _labels_ab()
    result = compute_drift_regions(labels, nm, DEFAULT_THRESHOLDS, primary_k=10)
    assert result.primary_k == 10


# ---------------------------------------------------------------------------
# compute_drift_regions — error cases
# ---------------------------------------------------------------------------


def test_k_mismatch_raises() -> None:
    """primary_k not matching neighborhood_metrics.k raises ValueError."""
    nm = _make_nm(k=10)
    labels = _labels_ab()
    with pytest.raises(ValueError, match="primary_k"):
        compute_drift_regions(labels, nm, DEFAULT_THRESHOLDS, primary_k=5)


def test_labels_length_mismatch_raises() -> None:
    """Labels length not matching per-point array length raises ValueError."""
    nm = _make_nm(n=100, k=10)
    labels = np.array(["A"] * 50, dtype=object)
    with pytest.raises(ValueError, match="50"):
        compute_drift_regions(labels, nm, DEFAULT_THRESHOLDS, primary_k=10)


# ---------------------------------------------------------------------------
# Frozen dataclass
# ---------------------------------------------------------------------------


def test_region_metrics_frozen() -> None:
    """RegionMetrics is a frozen dataclass."""
    from dataclasses import FrozenInstanceError

    nm = _make_nm_identical()
    labels = _labels_ab()
    result = compute_drift_regions(labels, nm, DEFAULT_THRESHOLDS, primary_k=10)
    region = result.regions[0]
    with pytest.raises(FrozenInstanceError):
        region.label = "new"  # type: ignore[misc]


def test_drift_region_analysis_frozen() -> None:
    """DriftRegionAnalysis is a frozen dataclass."""
    from dataclasses import FrozenInstanceError

    nm = _make_nm_identical()
    labels = _labels_ab()
    result = compute_drift_regions(labels, nm, DEFAULT_THRESHOLDS, primary_k=10)
    with pytest.raises(FrozenInstanceError):
        result.n_regions = 99  # type: ignore[misc]
