"""Tests for edm.io.exporters."""

import numpy as np
import pytest

from edm.io.exporters import _jaccard_band, _rank_band, format_text_report
from edm.metrics.neighborhood import NeighborhoodMetrics


def _make_metrics(k: int, jaccard: float, rank_corr: float) -> NeighborhoodMetrics:
    """Build a minimal NeighborhoodMetrics for testing the exporter."""
    n = 10
    return NeighborhoodMetrics(
        k=k,
        jaccard_mean=jaccard,
        jaccard_std=0.05,
        jaccard_per_point=np.full(n, jaccard),
        rank_correlation_mean=rank_corr,
        rank_correlation_std=0.02,
        rank_correlation_per_point=np.full(n, rank_corr),
        rank_correlation_n_defined=n,
    )


@pytest.fixture
def simple_results() -> dict[int, NeighborhoodMetrics]:
    return {
        5: _make_metrics(5, jaccard=0.85, rank_corr=0.92),
        10: _make_metrics(10, jaccard=0.72, rank_corr=0.88),
        25: _make_metrics(25, jaccard=0.60, rank_corr=0.78),
    }


def test_report_contains_paths(simple_results: dict) -> None:
    """Report includes the reference and candidate paths."""
    report = format_text_report(simple_results, "ref.npy", "cand.npy", 1000, 300, 768, [])
    assert "ref.npy" in report
    assert "cand.npy" in report


def test_report_contains_corpus_size(simple_results: dict) -> None:
    """Report includes the corpus size."""
    report = format_text_report(simple_results, "r.npy", "c.npy", 5000, 128, 256, [])
    assert "5,000" in report


def test_report_contains_dimensions(simple_results: dict) -> None:
    """Report includes dimensionalities for both matrices."""
    report = format_text_report(simple_results, "r.npy", "c.npy", 100, 300, 768, [])
    assert "A=300" in report
    assert "B=768" in report


def test_report_contains_all_k_values(simple_results: dict) -> None:
    """Report lists all requested k values."""
    report = format_text_report(simple_results, "r.npy", "c.npy", 100, 32, 32, [])
    for k in (5, 10, 25):
        assert f"k={k:3d}" in report


def test_report_warnings_shown(simple_results: dict) -> None:
    """Warnings are included in the report."""
    report = format_text_report(
        simple_results, "r.npy", "c.npy", 100, 32, 32,
        ["Matrix A contains 3 NaN value(s)."]
    )
    assert "NaN" in report


def test_report_no_warnings(simple_results: dict) -> None:
    """When no warnings, report shows (none)."""
    report = format_text_report(simple_results, "r.npy", "c.npy", 100, 32, 32, [])
    assert "(none)" in report


def test_report_severity_bands(simple_results: dict) -> None:
    """Severity band labels appear in Jaccard and rank correlation sections."""
    report = format_text_report(simple_results, "r.npy", "c.npy", 100, 32, 32, [])
    assert "LOW DRIFT" in report or "MODERATE DRIFT" in report or "HIGH DRIFT" in report


def test_report_interpretation_paragraph(simple_results: dict) -> None:
    """The interpretation section is present."""
    report = format_text_report(simple_results, "r.npy", "c.npy", 100, 32, 32, [])
    assert "Interpretation" in report


def test_report_nan_rank_corr_shown_as_undefined() -> None:
    """A NaN rank correlation is shown as UNDEFINED in the report."""
    m = _make_metrics(10, jaccard=0.5, rank_corr=float("nan"))
    report = format_text_report({10: m}, "r.npy", "c.npy", 10, 4, 4, [])
    assert "UNDEFINED" in report


# ---------------------------------------------------------------------------
# Severity band boundary tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value,expected", [
    (1.0, "LOW DRIFT"),
    (0.8, "LOW DRIFT"),
    (0.79, "MODERATE DRIFT"),
    (0.5, "MODERATE DRIFT"),
    (0.49, "HIGH DRIFT"),
    (0.0, "HIGH DRIFT"),
])
def test_jaccard_band_boundaries(value: float, expected: str) -> None:
    assert _jaccard_band(value) == expected


@pytest.mark.parametrize("value,expected", [
    (1.0, "LOW DRIFT"),
    (0.85, "LOW DRIFT"),
    (0.84, "MODERATE DRIFT"),
    (0.6, "MODERATE DRIFT"),
    (0.59, "HIGH DRIFT"),
    (0.0, "HIGH DRIFT"),
])
def test_rank_band_boundaries(value: float, expected: str) -> None:
    assert _rank_band(value) == expected


def test_high_drift_interpretation() -> None:
    """HIGH DRIFT interpretation mentions manual review."""
    m = _make_metrics(10, jaccard=0.3, rank_corr=0.4)
    report = format_text_report({10: m}, "r.npy", "c.npy", 10, 4, 4, [])
    assert "strongly recommended" in report or "substantial" in report


def test_low_drift_interpretation() -> None:
    """LOW DRIFT interpretation is positive."""
    m = _make_metrics(10, jaccard=0.95, rank_corr=0.97)
    report = format_text_report({10: m}, "r.npy", "c.npy", 10, 4, 4, [])
    assert "minimal" in report or "highly similar" in report


def test_fallback_k_when_no_k10() -> None:
    """When k=10 is absent the report uses the smallest available k."""
    results = {5: _make_metrics(5, jaccard=0.85, rank_corr=0.92)}
    report = format_text_report(results, "r.npy", "c.npy", 10, 4, 4, [])
    assert "Interpretation" in report
