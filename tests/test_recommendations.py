"""Tests for edm.analysis.recommendations."""

import pytest

from edm.analysis.drift_regions import DriftRegionAnalysis, RegionMetrics
from edm.analysis.recommendations import generate_recommendation
from edm.analysis.severity import Severity

# ---------------------------------------------------------------------------
# Action mapping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "severity,expected_action",
    [
        (Severity.LOW, "SAFE TO DEPLOY"),
        (Severity.MODERATE, "REVIEW RECOMMENDED"),
        (Severity.HIGH, "REVIEW REQUIRED"),
        (Severity.CRITICAL, "DO NOT DEPLOY"),
    ],
)
def test_action_matches_severity(severity: Severity, expected_action: str) -> None:
    """Action string corresponds to overall severity."""
    rec = generate_recommendation(severity, {})
    assert rec.action == expected_action


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def test_summary_low() -> None:
    """LOW severity has a non-empty summary."""
    rec = generate_recommendation(Severity.LOW, {})
    assert len(rec.summary) > 0


def test_summary_critical() -> None:
    """CRITICAL severity summary mentions deployment."""
    rec = generate_recommendation(Severity.CRITICAL, {})
    assert "deployment" in rec.summary.lower() or "deploy" in rec.summary.lower()


# ---------------------------------------------------------------------------
# Affected regions
# ---------------------------------------------------------------------------


def test_no_regions_empty_affected_list() -> None:
    """With no region_analysis, affected_regions is empty."""
    rec = generate_recommendation(Severity.MODERATE, {})
    assert rec.affected_regions == []


def _make_region_analysis(labels_affected: list[str], k: int = 10) -> DriftRegionAnalysis:
    """Build a minimal DriftRegionAnalysis for testing."""
    regions = []
    for lbl in labels_affected:
        regions.append(
            RegionMetrics(
                label=lbl,
                n_items=50,
                jaccard_mean=0.45,
                rank_correlation_mean=0.6,
                severity=Severity.HIGH,
            )
        )
    regions.append(
        RegionMetrics(
            label="unaffected",
            n_items=50,
            jaccard_mean=0.9,
            rank_correlation_mean=0.95,
            severity=Severity.LOW,
        )
    )
    n_aff = len(labels_affected)
    return DriftRegionAnalysis(
        regions=regions,
        primary_k=k,
        n_regions=len(regions),
        n_affected=n_aff,
        most_affected_label=labels_affected[0] if labels_affected else None,
    )


def test_affected_regions_listed() -> None:
    """Regions with severity > LOW are listed in affected_regions."""
    ra = _make_region_analysis(["electronics", "clothing"])
    rec = generate_recommendation(Severity.HIGH, {}, region_analysis=ra)
    assert "electronics" in rec.affected_regions
    assert "clothing" in rec.affected_regions
    assert "unaffected" not in rec.affected_regions


def test_no_affected_regions_when_all_low() -> None:
    """Empty affected_regions when no region has severity > LOW."""
    ra = DriftRegionAnalysis(
        regions=[
            RegionMetrics("A", 50, 0.9, 0.95, Severity.LOW),
            RegionMetrics("B", 50, 0.85, 0.9, Severity.LOW),
        ],
        primary_k=10,
        n_regions=2,
        n_affected=0,
        most_affected_label=None,
    )
    rec = generate_recommendation(Severity.LOW, {}, region_analysis=ra)
    assert rec.affected_regions == []


# ---------------------------------------------------------------------------
# Details content
# ---------------------------------------------------------------------------


def test_details_mentions_most_affected_region() -> None:
    """Details string mentions the most affected region label."""
    ra = _make_region_analysis(["electronics"])
    rec = generate_recommendation(Severity.HIGH, {"jaccard": Severity.HIGH}, region_analysis=ra)
    assert "electronics" in rec.details


def test_details_mentions_region_counts() -> None:
    """Details string mentions number of affected regions."""
    ra = _make_region_analysis(["A", "B"])
    rec = generate_recommendation(Severity.HIGH, {}, region_analysis=ra)
    assert "2" in rec.details


def test_details_uniform_drift_message() -> None:
    """When all regions are LOW, details mention uniform distribution."""
    ra = DriftRegionAnalysis(
        regions=[RegionMetrics("A", 50, 0.9, 0.95, Severity.LOW)],
        primary_k=10,
        n_regions=1,
        n_affected=0,
        most_affected_label=None,
    )
    rec = generate_recommendation(Severity.LOW, {}, region_analysis=ra)
    assert "uniform" in rec.details.lower() or "no concentrated" in rec.details.lower()


def test_details_mentions_cluster_disruption() -> None:
    """Details mention cluster disruption when cluster_ari is HIGH."""
    rec = generate_recommendation(
        Severity.HIGH, {"cluster_ari": Severity.HIGH}
    )
    assert "cluster" in rec.details.lower()


def test_details_mentions_distance_shift() -> None:
    """Details mention distance shift when ks_statistic is HIGH."""
    rec = generate_recommendation(
        Severity.HIGH, {"ks_statistic": Severity.HIGH}
    )
    assert "distance" in rec.details.lower()


# ---------------------------------------------------------------------------
# Frozen dataclass
# ---------------------------------------------------------------------------


def test_recommendation_frozen() -> None:
    """Recommendation is a frozen dataclass."""
    from dataclasses import FrozenInstanceError

    rec = generate_recommendation(Severity.LOW, {})
    with pytest.raises(FrozenInstanceError):
        rec.action = "something"  # type: ignore[misc]
