"""Tests for edm.io.exporters."""

import json

import numpy as np
import pytest

from edm.io.exporters import (
    ReportData,
    _jaccard_band,
    _rank_band,
    format_json_report,
    format_text_report,
)
from edm.metrics.distance import DistanceDistributionMetrics, GlobalGeometryMetrics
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


def _make_report(
    results: dict[int, NeighborhoodMetrics],
    a_path: str = "ref.npy",
    b_path: str = "cand.npy",
    n_items: int = 1000,
    dim_a: int = 300,
    dim_b: int = 768,
    warnings: list[str] | None = None,
) -> ReportData:
    """Build a minimal ReportData for testing."""
    return ReportData(
        embeddings_a_path=a_path,
        embeddings_b_path=b_path,
        n_items=n_items,
        dim_a=dim_a,
        dim_b=dim_b,
        warnings=warnings if warnings is not None else [],
        neighborhood_results=results,
    )


@pytest.fixture
def simple_results() -> dict[int, NeighborhoodMetrics]:
    return {
        5: _make_metrics(5, jaccard=0.85, rank_corr=0.92),
        10: _make_metrics(10, jaccard=0.72, rank_corr=0.88),
        25: _make_metrics(25, jaccard=0.60, rank_corr=0.78),
    }


@pytest.fixture
def simple_report(simple_results: dict[int, NeighborhoodMetrics]) -> ReportData:
    return _make_report(simple_results)


# ---------------------------------------------------------------------------
# Text report structure
# ---------------------------------------------------------------------------


def test_report_contains_paths(simple_report: ReportData) -> None:
    """Report includes the reference and candidate paths."""
    report = format_text_report(simple_report)
    assert "ref.npy" in report
    assert "cand.npy" in report


def test_report_contains_corpus_size(simple_results: dict[int, NeighborhoodMetrics]) -> None:
    """Report includes the corpus size."""
    report = format_text_report(_make_report(simple_results, n_items=5000))
    assert "5,000" in report


def test_report_contains_dimensions(simple_results: dict[int, NeighborhoodMetrics]) -> None:
    """Report includes dimensionalities for both matrices."""
    report = format_text_report(_make_report(simple_results, dim_a=300, dim_b=768))
    assert "A=300" in report
    assert "B=768" in report


def test_report_contains_all_k_values(simple_report: ReportData) -> None:
    """Report lists all requested k values."""
    report = format_text_report(simple_report)
    for k in (5, 10, 25):
        assert f"k={k:3d}" in report


def test_report_warnings_shown(simple_results: dict[int, NeighborhoodMetrics]) -> None:
    """Warnings are included in the report."""
    report = format_text_report(
        _make_report(simple_results, warnings=["Matrix A contains 3 NaN value(s)."])
    )
    assert "NaN" in report


def test_report_no_warnings(simple_report: ReportData) -> None:
    """When no warnings, report shows (none)."""
    report = format_text_report(simple_report)
    assert "(none)" in report


def test_report_severity_bands(simple_report: ReportData) -> None:
    """Severity band labels appear in Jaccard and rank correlation sections."""
    report = format_text_report(simple_report)
    assert "LOW DRIFT" in report or "MODERATE DRIFT" in report or "HIGH DRIFT" in report


def test_report_interpretation_paragraph(simple_report: ReportData) -> None:
    """The interpretation section is present."""
    report = format_text_report(simple_report)
    assert "Interpretation" in report


def test_report_nan_rank_corr_shown_as_undefined() -> None:
    """A NaN rank correlation is shown as UNDEFINED in the report."""
    m = _make_metrics(10, jaccard=0.5, rank_corr=float("nan"))
    report = format_text_report(_make_report({10: m}))
    assert "UNDEFINED" in report


# ---------------------------------------------------------------------------
# Severity band boundary tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value,expected",
    [
        (1.0, "LOW DRIFT"),
        (0.8, "LOW DRIFT"),
        (0.79, "MODERATE DRIFT"),
        (0.5, "MODERATE DRIFT"),
        (0.49, "HIGH DRIFT"),
        (0.0, "HIGH DRIFT"),
    ],
)
def test_jaccard_band_boundaries(value: float, expected: str) -> None:
    assert _jaccard_band(value) == expected


@pytest.mark.parametrize(
    "value,expected",
    [
        (1.0, "LOW DRIFT"),
        (0.85, "LOW DRIFT"),
        (0.84, "MODERATE DRIFT"),
        (0.6, "MODERATE DRIFT"),
        (0.59, "HIGH DRIFT"),
        (0.0, "HIGH DRIFT"),
    ],
)
def test_rank_band_boundaries(value: float, expected: str) -> None:
    assert _rank_band(value) == expected


def test_high_drift_interpretation() -> None:
    """HIGH DRIFT interpretation mentions manual review."""
    m = _make_metrics(10, jaccard=0.3, rank_corr=0.4)
    report = format_text_report(_make_report({10: m}))
    assert "strongly recommended" in report or "substantial" in report


def test_low_drift_interpretation() -> None:
    """LOW DRIFT interpretation is positive."""
    m = _make_metrics(10, jaccard=0.95, rank_corr=0.97)
    report = format_text_report(_make_report({10: m}))
    assert "minimal" in report or "highly similar" in report


def test_fallback_k_when_no_k10() -> None:
    """When k=10 is absent the report uses the smallest available k."""
    results = {5: _make_metrics(5, jaccard=0.85, rank_corr=0.92)}
    report = format_text_report(_make_report(results))
    assert "Interpretation" in report


# ---------------------------------------------------------------------------
# Phase 2 — distance and geometry sections
# ---------------------------------------------------------------------------


def test_report_contains_ks_section() -> None:
    """Distance distribution section appears when distance_metrics is provided."""
    dm = DistanceDistributionMetrics(
        ks_statistic=0.12, ks_pvalue=0.03, n_pairs_sampled=5000, was_truncated=True
    )
    m = _make_metrics(10, jaccard=0.85, rank_corr=0.90)
    report_data = _make_report({10: m})
    report_data = ReportData(
        **{**report_data.__dict__, "distance_metrics": dm}
    )
    text = format_text_report(report_data)
    assert "KS" in text
    assert "0.1200" in text


def test_report_contains_mantel_section() -> None:
    """Global geometry section appears when geometry_metrics is provided."""
    gm = GlobalGeometryMetrics(
        mantel_r=0.95, mantel_pvalue=0.001, n_pairs_sampled=5000, was_truncated=False
    )
    m = _make_metrics(10, jaccard=0.85, rank_corr=0.90)
    report_data = ReportData(
        embeddings_a_path="a.npy",
        embeddings_b_path="b.npy",
        n_items=100,
        dim_a=16,
        dim_b=16,
        warnings=[],
        neighborhood_results={10: m},
        geometry_metrics=gm,
    )
    text = format_text_report(report_data)
    assert "Mantel" in text
    assert "0.9500" in text


def test_report_overall_severity_shown() -> None:
    """Overall severity label appears in report header when set."""
    from edm.analysis.severity import Severity

    m = _make_metrics(10, jaccard=0.85, rank_corr=0.90)
    report_data = ReportData(
        embeddings_a_path="a.npy",
        embeddings_b_path="b.npy",
        n_items=100,
        dim_a=16,
        dim_b=16,
        warnings=[],
        neighborhood_results={10: m},
        overall_severity=Severity.MODERATE,
    )
    text = format_text_report(report_data)
    assert "MODERATE" in text


# ---------------------------------------------------------------------------
# JSON report
# ---------------------------------------------------------------------------


def test_json_report_valid_json(simple_report: ReportData) -> None:
    """format_json_report returns valid JSON."""
    text = format_json_report(simple_report)
    parsed = json.loads(text)
    assert isinstance(parsed, dict)


def test_json_report_top_level_keys(simple_report: ReportData) -> None:
    """JSON report has expected top-level keys."""
    parsed = json.loads(format_json_report(simple_report))
    for key in ("version", "reference", "candidate", "corpus", "warnings", "metrics"):
        assert key in parsed


def test_json_report_neighborhood_keys(simple_report: ReportData) -> None:
    """JSON report neighborhood results contain expected per-k keys."""
    parsed = json.loads(format_json_report(simple_report))
    results = parsed["metrics"]["neighborhood"]["results"]
    for k_str in ("5", "10", "25"):
        assert k_str in results
        entry = results[k_str]
        assert "jaccard_mean" in entry
        assert "rank_correlation_mean" in entry


def test_json_report_k_values_list(simple_report: ReportData) -> None:
    """JSON report includes sorted k_values list."""
    parsed = json.loads(format_json_report(simple_report))
    assert parsed["metrics"]["neighborhood"]["k_values"] == [5, 10, 25]


def test_json_report_with_distance_metrics() -> None:
    """JSON report includes distance_distribution section when provided."""
    dm = DistanceDistributionMetrics(
        ks_statistic=0.15, ks_pvalue=0.02, n_pairs_sampled=3000, was_truncated=True
    )
    m = _make_metrics(10, jaccard=0.85, rank_corr=0.90)
    report_data = ReportData(
        embeddings_a_path="a.npy",
        embeddings_b_path="b.npy",
        n_items=100,
        dim_a=16,
        dim_b=16,
        warnings=[],
        neighborhood_results={10: m},
        distance_metrics=dm,
    )
    parsed = json.loads(format_json_report(report_data))
    dd = parsed["metrics"]["distance_distribution"]
    assert abs(dd["ks_statistic"] - 0.15) < 1e-9
    assert dd["was_truncated"] is True


def test_json_report_per_point_excluded_by_default(simple_report: ReportData) -> None:
    """Per-point arrays are absent when include_per_point is False."""
    parsed = json.loads(format_json_report(simple_report))
    for entry in parsed["metrics"]["neighborhood"]["results"].values():
        assert "jaccard_per_point" not in entry


def test_json_report_per_point_included_when_flag_set(
    simple_results: dict[int, NeighborhoodMetrics],
) -> None:
    """Per-point arrays appear in JSON when include_per_point=True."""
    report_data = ReportData(
        embeddings_a_path="a.npy",
        embeddings_b_path="b.npy",
        n_items=10,
        dim_a=4,
        dim_b=4,
        warnings=[],
        neighborhood_results={10: _make_metrics(10, jaccard=0.9, rank_corr=0.95)},
        include_per_point=True,
    )
    parsed = json.loads(format_json_report(report_data))
    entry = parsed["metrics"]["neighborhood"]["results"]["10"]
    assert "jaccard_per_point" in entry
    assert isinstance(entry["jaccard_per_point"], list)


def test_json_report_nan_rank_corr_is_null() -> None:
    """NaN rank correlation serialises as JSON null."""
    m = _make_metrics(10, jaccard=0.5, rank_corr=float("nan"))
    report_data = ReportData(
        embeddings_a_path="a.npy",
        embeddings_b_path="b.npy",
        n_items=10,
        dim_a=4,
        dim_b=4,
        warnings=[],
        neighborhood_results={10: m},
    )
    parsed = json.loads(format_json_report(report_data))
    assert parsed["metrics"]["neighborhood"]["results"]["10"]["rank_correlation_mean"] is None


def test_json_report_with_geometry_metrics() -> None:
    """JSON report includes global_geometry section when geometry_metrics is provided."""
    gm = GlobalGeometryMetrics(
        mantel_r=0.93, mantel_pvalue=0.0005, n_pairs_sampled=4000, was_truncated=False
    )
    m = _make_metrics(10, jaccard=0.85, rank_corr=0.90)
    report_data = ReportData(
        embeddings_a_path="a.npy",
        embeddings_b_path="b.npy",
        n_items=100,
        dim_a=16,
        dim_b=16,
        warnings=[],
        neighborhood_results={10: m},
        geometry_metrics=gm,
    )
    parsed = json.loads(format_json_report(report_data))
    gg = parsed["metrics"]["global_geometry"]
    assert abs(gg["mantel_r"] - 0.93) < 1e-9
    assert gg["was_truncated"] is False


def test_band_fallback_for_negative_value() -> None:
    """_band returns last band label when value falls below all thresholds."""
    from edm.io.exporters import _band

    bands = [(0.5, "OK"), (0.0, "BAD")]
    assert _band(-0.1, bands) == "BAD"
