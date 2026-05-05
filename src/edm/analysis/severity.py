"""Severity classification: map metric values to LOW / MODERATE / HIGH / CRITICAL levels."""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum


class Severity(StrEnum):
    """Drift severity level, ordered from least to most severe."""

    LOW = "LOW"
    MODERATE = "MODERATE"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


_SEVERITY_ORDER: list[Severity] = [
    Severity.LOW,
    Severity.MODERATE,
    Severity.HIGH,
    Severity.CRITICAL,
]


@dataclass(frozen=True)
class SeverityThreshold:
    """Boundary values for classifying a single metric's drift severity.

    Attributes:
        metric: Name of the metric this threshold applies to.
        low_moderate: Boundary between LOW and MODERATE.
        moderate_high: Boundary between MODERATE and HIGH.
        high_critical: Boundary between HIGH and CRITICAL.
        higher_is_better: True if higher metric values indicate less drift
            (e.g. Jaccard, Mantel r). False for metrics where lower is better
            (e.g. KS statistic).
    """

    metric: str
    low_moderate: float
    moderate_high: float
    high_critical: float
    higher_is_better: bool


#: Default severity thresholds for all Phase 2 and Phase 3 metrics.
DEFAULT_THRESHOLDS: dict[str, SeverityThreshold] = {
    "jaccard": SeverityThreshold(
        metric="jaccard",
        low_moderate=0.8,
        moderate_high=0.5,
        high_critical=0.2,
        higher_is_better=True,
    ),
    "rank_correlation": SeverityThreshold(
        metric="rank_correlation",
        low_moderate=0.85,
        moderate_high=0.6,
        high_critical=0.3,
        higher_is_better=True,
    ),
    "ks_statistic": SeverityThreshold(
        metric="ks_statistic",
        low_moderate=0.1,
        moderate_high=0.2,
        high_critical=0.4,
        higher_is_better=False,
    ),
    "mantel_r": SeverityThreshold(
        metric="mantel_r",
        low_moderate=0.95,
        moderate_high=0.8,
        high_critical=0.5,
        higher_is_better=True,
    ),
    "cluster_ari": SeverityThreshold(
        metric="cluster_ari",
        low_moderate=0.8,
        moderate_high=0.5,
        high_critical=0.2,
        higher_is_better=True,
    ),
    "hubness_correlation": SeverityThreshold(
        metric="hubness_correlation",
        low_moderate=0.8,
        moderate_high=0.5,
        high_critical=0.2,
        higher_is_better=True,
    ),
}


def classify_severity(value: float, threshold: SeverityThreshold) -> Severity:
    """Classify a single metric value against its threshold table.

    Args:
        value: The metric value to classify.
        threshold: The SeverityThreshold for this metric.

    Returns:
        The Severity level for this value.
    """
    if threshold.higher_is_better:
        if value >= threshold.low_moderate:
            return Severity.LOW
        if value >= threshold.moderate_high:
            return Severity.MODERATE
        if value >= threshold.high_critical:
            return Severity.HIGH
        return Severity.CRITICAL
    else:
        if value <= threshold.low_moderate:
            return Severity.LOW
        if value <= threshold.moderate_high:
            return Severity.MODERATE
        if value <= threshold.high_critical:
            return Severity.HIGH
        return Severity.CRITICAL


def aggregate_severity(severities: Sequence[Severity]) -> Severity:
    """Return the worst (highest) severity from a collection.

    Args:
        severities: Collection of Severity values. If empty, returns LOW.

    Returns:
        The most severe level present in the sequence.
    """
    if not severities:
        return Severity.LOW
    return max(severities, key=lambda s: _SEVERITY_ORDER.index(s))
