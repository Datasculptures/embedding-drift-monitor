"""Tests for edm.analysis.severity."""

import pytest  # noqa: F401 — used by parametrize and raises

from edm.analysis.severity import (
    DEFAULT_THRESHOLDS,
    Severity,
    SeverityThreshold,
    aggregate_severity,
    classify_severity,
)

# ---------------------------------------------------------------------------
# Severity enum
# ---------------------------------------------------------------------------


def test_severity_str_values() -> None:
    """Severity members have expected string values."""
    assert str(Severity.LOW) == "LOW"
    assert str(Severity.MODERATE) == "MODERATE"
    assert str(Severity.HIGH) == "HIGH"
    assert str(Severity.CRITICAL) == "CRITICAL"


# ---------------------------------------------------------------------------
# classify_severity — higher_is_better=True
# ---------------------------------------------------------------------------

_JACCARD_THRESH = SeverityThreshold(
    metric="jaccard",
    low_moderate=0.8,
    moderate_high=0.5,
    high_critical=0.2,
    higher_is_better=True,
)


@pytest.mark.parametrize(
    "value,expected",
    [
        (1.0, Severity.LOW),
        (0.8, Severity.LOW),
        (0.79, Severity.MODERATE),
        (0.5, Severity.MODERATE),
        (0.49, Severity.HIGH),
        (0.2, Severity.HIGH),
        (0.19, Severity.CRITICAL),
        (0.0, Severity.CRITICAL),
    ],
)
def test_classify_higher_is_better(value: float, expected: Severity) -> None:
    """classify_severity correctly maps values for higher_is_better threshold."""
    assert classify_severity(value, _JACCARD_THRESH) == expected


# ---------------------------------------------------------------------------
# classify_severity — higher_is_better=False
# ---------------------------------------------------------------------------

_KS_THRESH = SeverityThreshold(
    metric="ks_statistic",
    low_moderate=0.1,
    moderate_high=0.2,
    high_critical=0.4,
    higher_is_better=False,
)


@pytest.mark.parametrize(
    "value,expected",
    [
        (0.0, Severity.LOW),
        (0.1, Severity.LOW),
        (0.11, Severity.MODERATE),
        (0.2, Severity.MODERATE),
        (0.21, Severity.HIGH),
        (0.4, Severity.HIGH),
        (0.41, Severity.CRITICAL),
        (1.0, Severity.CRITICAL),
    ],
)
def test_classify_lower_is_better(value: float, expected: Severity) -> None:
    """classify_severity correctly maps values for lower_is_better threshold."""
    assert classify_severity(value, _KS_THRESH) == expected


# ---------------------------------------------------------------------------
# aggregate_severity
# ---------------------------------------------------------------------------


def test_aggregate_returns_worst() -> None:
    """aggregate_severity returns the highest severity in the list."""
    assert aggregate_severity([Severity.LOW, Severity.HIGH, Severity.MODERATE]) == Severity.HIGH


def test_aggregate_all_same() -> None:
    """aggregate_severity with identical values returns that severity."""
    assert aggregate_severity([Severity.MODERATE, Severity.MODERATE]) == Severity.MODERATE


def test_aggregate_single() -> None:
    """aggregate_severity with a single element returns that element."""
    assert aggregate_severity([Severity.CRITICAL]) == Severity.CRITICAL


def test_aggregate_empty_returns_low() -> None:
    """aggregate_severity on empty list returns LOW."""
    assert aggregate_severity([]) == Severity.LOW


def test_aggregate_critical_wins() -> None:
    """CRITICAL always wins over all other severities."""
    all_severities = [Severity.LOW, Severity.MODERATE, Severity.HIGH, Severity.CRITICAL]
    assert aggregate_severity(all_severities) == Severity.CRITICAL


# ---------------------------------------------------------------------------
# DEFAULT_THRESHOLDS
# ---------------------------------------------------------------------------


def test_default_thresholds_keys() -> None:
    """DEFAULT_THRESHOLDS contains all expected metric keys."""
    for key in ("jaccard", "rank_correlation", "ks_statistic", "mantel_r"):
        assert key in DEFAULT_THRESHOLDS


def test_default_thresholds_directions() -> None:
    """Higher-is-better flag is correct for each default metric."""
    assert DEFAULT_THRESHOLDS["jaccard"].higher_is_better is True
    assert DEFAULT_THRESHOLDS["rank_correlation"].higher_is_better is True
    assert DEFAULT_THRESHOLDS["ks_statistic"].higher_is_better is False
    assert DEFAULT_THRESHOLDS["mantel_r"].higher_is_better is True


def test_default_thresholds_ordering() -> None:
    """Threshold boundaries are internally consistent (low > moderate > high for HIB)."""
    for thresh in DEFAULT_THRESHOLDS.values():
        if thresh.higher_is_better:
            assert thresh.low_moderate > thresh.moderate_high > thresh.high_critical
        else:
            assert thresh.low_moderate < thresh.moderate_high < thresh.high_critical


def test_default_threshold_is_frozen() -> None:
    """SeverityThreshold instances are frozen dataclasses."""
    from dataclasses import FrozenInstanceError

    thresh = DEFAULT_THRESHOLDS["jaccard"]
    with pytest.raises(FrozenInstanceError):
        thresh.low_moderate = 0.5  # type: ignore[misc]
