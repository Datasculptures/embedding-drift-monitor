"""Tests for format_markdown_report in edm.io.exporters."""

import numpy as np

from edm.analysis.drift_regions import DriftRegionAnalysis, RegionMetrics
from edm.analysis.recommendations import Recommendation
from edm.analysis.severity import Severity
from edm.io.exporters import ReportData, _escape_markdown, format_markdown_report
from edm.metrics.cluster import ClusterInfo, ClusterStabilityMetrics
from edm.metrics.distance import DistanceDistributionMetrics, GlobalGeometryMetrics
from edm.metrics.hubness import HubnessMetrics
from edm.metrics.neighborhood import NeighborhoodMetrics

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _nm(k: int = 10, j: float = 0.8, rc: float = 0.9, n: int = 100) -> NeighborhoodMetrics:
    return NeighborhoodMetrics(
        k=k,
        jaccard_mean=j,
        jaccard_std=0.05,
        jaccard_per_point=np.full(n, j),
        rank_correlation_mean=rc,
        rank_correlation_std=0.03,
        rank_correlation_per_point=np.full(n, rc),
        rank_correlation_n_defined=n,
    )


def _base_report(**kwargs: object) -> ReportData:
    defaults: dict[str, object] = {
        "embeddings_a_path": "ref.npy",
        "embeddings_b_path": "cand.npy",
        "n_items": 100,
        "dim_a": 16,
        "dim_b": 16,
        "warnings": [],
        "neighborhood_results": {10: _nm()},
        "overall_severity": Severity.LOW,
        "metric_severities": {"jaccard": Severity.LOW},
        "recommendation": Recommendation(
            action="SAFE TO DEPLOY",
            summary="Minimal drift.",
            details="All metrics are within normal bounds.",
            affected_regions=[],
        ),
    }
    defaults.update(kwargs)
    return ReportData(**defaults)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Structure tests
# ---------------------------------------------------------------------------


def test_markdown_contains_title() -> None:
    """Output contains the level-1 title."""
    out = format_markdown_report(_base_report())
    assert "# Embedding Drift Monitor" in out


def test_markdown_contains_metadata_table() -> None:
    """Output contains a metadata table with reference and candidate."""
    out = format_markdown_report(_base_report())
    assert "| Reference |" in out
    assert "| Candidate |" in out
    assert r"ref\.npy" in out


def test_markdown_contains_corpus_size() -> None:
    """Output metadata table contains the corpus size."""
    out = format_markdown_report(_base_report())
    assert "100" in out


def test_markdown_contains_edm_version() -> None:
    """Output metadata table contains the EDM version."""
    from edm import __version__

    out = format_markdown_report(_base_report())
    assert __version__ in out


def test_markdown_contains_neighbourhood_section() -> None:
    """Output contains the Neighbourhood Stability section."""
    out = format_markdown_report(_base_report())
    assert "## Neighbourhood Stability" in out


def test_markdown_contains_rank_correlation_section() -> None:
    """Output contains the Rank Correlation section."""
    out = format_markdown_report(_base_report())
    assert "## Neighbourhood Rank Correlation" in out


def test_markdown_contains_recommendation_section() -> None:
    """Output contains the Recommendation section."""
    out = format_markdown_report(_base_report())
    assert "## Recommendation" in out


def test_markdown_contains_methodology_section() -> None:
    """Output contains the Methodology section."""
    out = format_markdown_report(_base_report())
    assert "## Methodology" in out


def test_markdown_contains_footer() -> None:
    """Output contains the datasculptures footer."""
    out = format_markdown_report(_base_report())
    assert "datasculptures.com" in out


# ---------------------------------------------------------------------------
# Optional sections present/absent
# ---------------------------------------------------------------------------


def test_distance_section_present_when_provided() -> None:
    """Distance Distribution section appears when distance_metrics is provided."""
    dm = DistanceDistributionMetrics(
        ks_statistic=0.12, ks_pvalue=0.05, n_pairs_sampled=500, was_truncated=False
    )
    out = format_markdown_report(_base_report(distance_metrics=dm))
    assert "## Distance Distribution" in out


def test_distance_section_absent_when_none() -> None:
    """Distance Distribution section is absent when distance_metrics is None."""
    out = format_markdown_report(_base_report(distance_metrics=None))
    assert "## Distance Distribution" not in out


def test_geometry_section_present_when_provided() -> None:
    """Global Geometry section appears when geometry_metrics is provided."""
    gm = GlobalGeometryMetrics(
        mantel_r=0.9, mantel_pvalue=0.01, n_pairs_sampled=500, was_truncated=False
    )
    out = format_markdown_report(_base_report(geometry_metrics=gm))
    assert "## Global Geometry" in out


def test_geometry_section_absent_when_none() -> None:
    """Global Geometry section is absent when geometry_metrics is None."""
    out = format_markdown_report(_base_report(geometry_metrics=None))
    assert "## Global Geometry" not in out


def test_cluster_section_present_when_provided() -> None:
    """Cluster Membership section appears when cluster_metrics is provided."""
    empty = np.empty(0, dtype=np.int64)
    cm = ClusterStabilityMetrics(
        ari=0.85,
        cluster_info_a=ClusterInfo(n_clusters=3, n_noise=5, labels=empty),
        cluster_info_b=ClusterInfo(n_clusters=4, n_noise=3, labels=empty),
        min_cluster_size=5,
        per_cluster_stability=np.array([0.9, 0.8, 0.7]),
    )
    out = format_markdown_report(_base_report(cluster_metrics=cm))
    assert "## Cluster Membership" in out


def test_hubness_section_present_when_provided() -> None:
    """Hubness section appears when hubness_metrics is provided."""
    hm = HubnessMetrics(
        hubness_correlation=0.88,
        hubness_pvalue=0.001,
        nk_a=np.zeros(100, dtype=np.int64),
        nk_b=np.zeros(100, dtype=np.int64),
        k=10,
        skewness_a=1.2,
        skewness_b=1.1,
    )
    out = format_markdown_report(_base_report(hubness_metrics=hm))
    assert "## Hubness" in out


# ---------------------------------------------------------------------------
# Region table
# ---------------------------------------------------------------------------


def _make_ra() -> DriftRegionAnalysis:
    return DriftRegionAnalysis(
        regions=[
            RegionMetrics("electronics", 120, 0.62, 0.78, Severity.MODERATE),
            RegionMetrics("books", 200, 0.87, 0.93, Severity.LOW),
        ],
        primary_k=10,
        n_regions=2,
        n_affected=1,
        most_affected_label="electronics",
    )


def test_region_table_present_when_provided() -> None:
    """Drift Regions section appears when region_analysis is provided."""
    out = format_markdown_report(_base_report(region_analysis=_make_ra()))
    assert "## Drift Regions" in out


def test_region_table_absent_when_none() -> None:
    """Drift Regions section absent when region_analysis is None."""
    out = format_markdown_report(_base_report(region_analysis=None))
    assert "## Drift Regions" not in out


def test_region_table_contains_labels() -> None:
    """Region table lists the region labels."""
    out = format_markdown_report(_base_report(region_analysis=_make_ra()))
    assert "electronics" in out
    assert "books" in out


# ---------------------------------------------------------------------------
# Markdown escaping
# ---------------------------------------------------------------------------


def test_escape_markdown_pipe() -> None:
    """Pipe character is escaped."""
    assert _escape_markdown("a|b") == r"a\|b"


def test_escape_markdown_asterisk() -> None:
    """Asterisk is escaped."""
    assert _escape_markdown("a*b") == r"a\*b"


def test_escape_markdown_label_with_special_chars() -> None:
    """Label containing markdown-special chars is escaped in region table."""
    ra = DriftRegionAnalysis(
        regions=[RegionMetrics("foo|bar*baz", 10, 0.7, 0.8, Severity.MODERATE)],
        primary_k=10,
        n_regions=1,
        n_affected=1,
        most_affected_label="foo|bar*baz",
    )
    out = format_markdown_report(_base_report(region_analysis=ra))
    assert r"foo\|bar\*baz" in out


def test_escape_markdown_reference_path() -> None:
    """Reference path with special characters is escaped in metadata table."""
    out = format_markdown_report(
        _base_report(embeddings_a_path="path/to/ref_v1.npy")
    )
    # underscore and dot are escaped; forward slash is not a markdown special char
    assert r"ref\_v1\.npy" in out
