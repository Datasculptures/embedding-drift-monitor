"""Per-region drift reporting: identify and rank regions of significant embedding shift."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from edm.analysis.severity import Severity, SeverityThreshold, classify_severity
from edm.metrics.neighborhood import NeighborhoodMetrics

_SEVERITY_ORDER: list[Severity] = [
    Severity.LOW,
    Severity.MODERATE,
    Severity.HIGH,
    Severity.CRITICAL,
]


@dataclass(frozen=True)
class RegionMetrics:
    """Drift metrics for a single labeled region.

    Attributes:
        label: The region label.
        n_items: Number of items in this region.
        jaccard_mean: Mean Jaccard neighbourhood stability for items in this
            region at the primary k value.
        rank_correlation_mean: Mean Spearman rank correlation for this region.
            NaN when all per-point correlations are undefined.
        severity: Severity classification based on jaccard_mean.
    """

    label: str
    n_items: int
    jaccard_mean: float
    rank_correlation_mean: float
    severity: Severity


@dataclass(frozen=True)
class DriftRegionAnalysis:
    """Complete region-level drift analysis.

    Attributes:
        regions: List of RegionMetrics sorted by severity descending (most
            affected first), then jaccard_mean ascending within the same
            severity band, then label alphabetically.
        primary_k: The k value used for region metrics.
        n_regions: Total number of regions.
        n_affected: Number of regions with severity > LOW.
        most_affected_label: Label of the most affected (first) region, or
            None if all regions are LOW severity.
    """

    regions: list[RegionMetrics]
    primary_k: int
    n_regions: int
    n_affected: int
    most_affected_label: str | None


def compute_drift_regions(
    labels: npt.NDArray[Any],
    neighborhood_metrics: NeighborhoodMetrics,
    thresholds: dict[str, SeverityThreshold],
    primary_k: int = 10,
) -> DriftRegionAnalysis:
    """Compute per-region drift metrics from pre-computed neighbourhood metrics.

    For each unique label, slices the per-point Jaccard and rank-correlation
    arrays from the provided NeighborhoodMetrics and computes region-level means
    and severity.

    Args:
        labels: Array of shape (n_items,) with string labels.
        neighborhood_metrics: Pre-computed NeighborhoodMetrics at primary_k.
        thresholds: Severity threshold table for classification.
        primary_k: The k value to use. Must match neighborhood_metrics.k.

    Returns:
        A DriftRegionAnalysis with regions ranked from most to least affected.

    Raises:
        ValueError: If labels length does not match the per-point array length,
            or if primary_k does not match neighborhood_metrics.k.
    """
    if neighborhood_metrics.k != primary_k:
        raise ValueError(
            f"primary_k={primary_k} does not match "
            f"neighborhood_metrics.k={neighborhood_metrics.k}."
        )

    n_items = len(labels)
    n_pp = len(neighborhood_metrics.jaccard_per_point)
    if n_pp != n_items:
        raise ValueError(
            f"labels has {n_items} items but neighborhood_metrics has "
            f"{n_pp} per-point scores."
        )

    jaccard_pp = neighborhood_metrics.jaccard_per_point
    rank_pp = neighborhood_metrics.rank_correlation_per_point
    jaccard_thresh = thresholds.get("jaccard")

    unique_labels = sorted({str(lbl) for lbl in labels.tolist()})
    regions: list[RegionMetrics] = []

    for lbl in unique_labels:
        mask = labels == lbl
        j_scores = jaccard_pp[mask]
        r_scores = rank_pp[mask]

        j_mean = float(np.mean(j_scores))
        defined = r_scores[~np.isnan(r_scores)]
        r_mean = float(np.mean(defined)) if len(defined) > 0 else float("nan")

        sev = (
            classify_severity(j_mean, jaccard_thresh)
            if jaccard_thresh is not None
            else Severity.LOW
        )

        regions.append(
            RegionMetrics(
                label=lbl,
                n_items=int(np.sum(mask)),
                jaccard_mean=j_mean,
                rank_correlation_mean=r_mean,
                severity=sev,
            )
        )

    def _sort_key(r: RegionMetrics) -> tuple[int, float, str]:
        sev_rank = len(_SEVERITY_ORDER) - 1 - _SEVERITY_ORDER.index(r.severity)
        return (sev_rank, r.jaccard_mean, r.label)

    regions.sort(key=_sort_key)

    n_affected = sum(1 for r in regions if r.severity != Severity.LOW)
    most_affected = regions[0].label if n_affected > 0 else None

    return DriftRegionAnalysis(
        regions=regions,
        primary_k=primary_k,
        n_regions=len(regions),
        n_affected=n_affected,
        most_affected_label=most_affected,
    )
