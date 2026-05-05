"""Actionable recommendations derived from drift severity and metric patterns."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from edm.analysis.severity import Severity

if TYPE_CHECKING:
    from edm.analysis.drift_regions import DriftRegionAnalysis

_ACTIONS: dict[Severity, str] = {
    Severity.LOW: "SAFE TO DEPLOY",
    Severity.MODERATE: "REVIEW RECOMMENDED",
    Severity.HIGH: "REVIEW REQUIRED",
    Severity.CRITICAL: "DO NOT DEPLOY",
}

_SUMMARIES: dict[Severity, str] = {
    Severity.LOW: "Embedding spaces are structurally similar. Drift is minimal.",
    Severity.MODERATE: "Moderate drift detected across one or more structural dimensions.",
    Severity.HIGH: "Significant drift detected. Manual review is required before deployment.",
    Severity.CRITICAL: "Critical structural drift detected. Deployment is not recommended.",
}


@dataclass(frozen=True)
class Recommendation:
    """A deployment recommendation based on overall drift severity.

    Attributes:
        action: One of "SAFE TO DEPLOY", "REVIEW RECOMMENDED",
            "REVIEW REQUIRED", "DO NOT DEPLOY".
        summary: One-sentence summary of the situation.
        details: Multi-sentence explanation incorporating specific findings.
        affected_regions: List of region labels with severity above LOW.
            Empty when no labels were provided.
    """

    action: str
    summary: str
    details: str
    affected_regions: list[str]


def generate_recommendation(
    overall_severity: Severity,
    severities: dict[str, Severity],
    region_analysis: DriftRegionAnalysis | None = None,
) -> Recommendation:
    """Generate a deployment recommendation from metric results.

    Examines the contributing metrics and any region analysis to build a
    specific, factual details string alongside the severity-derived action.

    Args:
        overall_severity: Aggregate severity across all metrics.
        severities: Per-metric severity dict from classify_severity calls.
        region_analysis: Optional region-level drift breakdown.

    Returns:
        A frozen Recommendation dataclass.
    """
    action = _ACTIONS[overall_severity]
    summary = _SUMMARIES[overall_severity]

    detail_parts: list[str] = []

    # Neighbourhood stability driver
    j_sev = severities.get("jaccard")
    if j_sev is not None and j_sev != Severity.LOW:
        if j_sev == Severity.CRITICAL:
            detail_parts.append(
                "Neighbourhood stability is critically low — "
                "the majority of close neighbours have changed."
            )
        elif j_sev == Severity.HIGH:
            detail_parts.append(
                "A substantial fraction of close neighbours have changed."
            )
        else:
            detail_parts.append("Neighbourhood membership has shifted moderately.")

    # Cluster driver
    ari_sev = severities.get("cluster_ari")
    if ari_sev is not None and ari_sev != Severity.LOW:
        if ari_sev >= Severity.HIGH:
            detail_parts.append("Cluster structure shows significant disruption.")
        else:
            detail_parts.append("Cluster structure shows moderate changes.")

    # Distance distribution driver
    ks_sev = severities.get("ks_statistic")
    if ks_sev is not None and ks_sev != Severity.LOW:
        detail_parts.append(
            "Pairwise distance distribution has shifted from the reference space."
        )

    # Region findings
    affected_regions: list[str] = []
    if region_analysis is not None:
        n_aff = region_analysis.n_affected
        n_total = region_analysis.n_regions
        if n_aff > 0 and region_analysis.most_affected_label is not None:
            affected_regions = [
                r.label for r in region_analysis.regions if r.severity != Severity.LOW
            ]
            most = region_analysis.most_affected_label
            most_region = next(
                (r for r in region_analysis.regions if r.label == most), None
            )
            j_str = (
                f"{most_region.jaccard_mean:.2f}" if most_region is not None else "N/A"
            )
            detail_parts.append(
                f"Drift is concentrated in {n_aff} of {n_total} regions. "
                f"The most affected region is '{most}' "
                f"with neighbourhood stability of {j_str}."
            )
        else:
            detail_parts.append(
                f"Drift is distributed uniformly across {n_total} regions "
                "with no concentrated hotspots."
            )

    details = " ".join(detail_parts) if detail_parts else summary

    return Recommendation(
        action=action,
        summary=summary,
        details=details,
        affected_regions=affected_regions,
    )
