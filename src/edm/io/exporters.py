"""Report formatters: text and JSON output for EDM drift reports."""

import json
import textwrap
from dataclasses import dataclass, field

from edm.analysis.severity import Severity
from edm.metrics.cluster import ClusterStabilityMetrics
from edm.metrics.distance import DistanceDistributionMetrics, GlobalGeometryMetrics
from edm.metrics.hubness import HubnessMetrics
from edm.metrics.neighborhood import NeighborhoodMetrics

_SEPARATOR = "=" * 60
_DIVIDER = "-" * 60

# Phase 1 lightweight severity bands — kept for backward compatibility and quick command.
_JACCARD_BANDS = [(0.8, "LOW DRIFT"), (0.5, "MODERATE DRIFT"), (0.0, "HIGH DRIFT")]
_RANK_BANDS = [(0.85, "LOW DRIFT"), (0.6, "MODERATE DRIFT"), (0.0, "HIGH DRIFT")]


@dataclass
class ReportData:
    """All data required to format an EDM drift report.

    Attributes:
        embeddings_a_path: Display name for the reference embedding file.
        embeddings_b_path: Display name for the candidate embedding file.
        n_items: Number of items in the corpus.
        dim_a: Dimensionality of the reference embeddings.
        dim_b: Dimensionality of the candidate embeddings.
        warnings: Validation warnings from the embedding pair check.
        neighborhood_results: Dict mapping k → NeighborhoodMetrics.
        distance_metrics: KS distribution shift result, or None if skipped.
        geometry_metrics: Mantel geometry result, or None if skipped.
        cluster_metrics: HDBSCAN cluster stability result, or None if skipped.
        hubness_metrics: Hubness N_k shift result, or None if skipped.
        overall_severity: Aggregated worst-case severity, or None if not classified.
        metric_severities: Per-metric severity dict, or None if not classified.
        include_per_point: Whether per-point arrays are included in JSON output.
    """

    embeddings_a_path: str
    embeddings_b_path: str
    n_items: int
    dim_a: int
    dim_b: int
    warnings: list[str]
    neighborhood_results: dict[int, NeighborhoodMetrics]
    distance_metrics: DistanceDistributionMetrics | None = None
    geometry_metrics: GlobalGeometryMetrics | None = None
    cluster_metrics: ClusterStabilityMetrics | None = None
    hubness_metrics: HubnessMetrics | None = None
    overall_severity: Severity | None = None
    metric_severities: dict[str, Severity] = field(default_factory=dict)
    include_per_point: bool = False


def _band(value: float, bands: list[tuple[float, str]]) -> str:
    """Return the severity label for a metric value using a band table.

    Args:
        value: The metric value.
        bands: List of (threshold, label) pairs in descending threshold order.

    Returns:
        The matching severity label string.
    """
    for threshold, label in bands:
        if value >= threshold:
            return label
    return bands[-1][1]


def _jaccard_band(value: float) -> str:
    """Return the drift severity label for a Jaccard mean value."""
    return _band(value, _JACCARD_BANDS)


def _rank_band(value: float) -> str:
    """Return the drift severity label for a rank correlation mean value."""
    return _band(value, _RANK_BANDS)


def _interpretation(metrics_k10: NeighborhoodMetrics) -> str:
    """Generate a brief interpretation paragraph from k=10 metrics.

    Args:
        metrics_k10: NeighborhoodMetrics at k=10.

    Returns:
        A concise multi-sentence interpretation string.
    """
    j = metrics_k10.jaccard_mean
    r = metrics_k10.rank_correlation_mean
    lost_pct = round((1.0 - j) * 100)

    j_label = _jaccard_band(j)
    r_label = _rank_band(r) if r == r else "UNDEFINED"  # NaN check: NaN != NaN

    if j_label == "LOW DRIFT" and r_label == "LOW DRIFT":
        return (
            "Embedding spaces are highly similar. Drift is minimal. "
            "Safe to deploy the candidate model without structural concerns."
        )

    if j_label in ("LOW DRIFT", "MODERATE DRIFT") and r_label == "LOW DRIFT":
        return (
            f"Neighbourhood membership shifts somewhat "
            f"(approximately {lost_pct}% of close neighbours at k=10 changed), "
            f"but rank ordering is well preserved. "
            f"Likely safe for ranking-based applications."
        )

    if j_label == "MODERATE DRIFT":
        return (
            f"Neighbourhood structure shows moderate drift. "
            f"Approximately {lost_pct}% of close neighbours (k=10) are no longer "
            f"present in the candidate space. "
            f"Review affected regions before deployment."
        )

    return (
        f"Neighbourhood structure shows substantial drift. "
        f"Approximately {lost_pct}% of close neighbours (k=10) have changed. "
        f"Manual review strongly recommended before deployment."
    )


def format_text_report(report: ReportData) -> str:
    """Format a drift report as human-readable text.

    Args:
        report: ReportData containing all metric results and metadata.

    Returns:
        A formatted multi-line text report string.
    """
    lines: list[str] = []
    a = lines.append

    severity_label = (
        f"  Overall severity: {report.overall_severity}"
        if report.overall_severity is not None
        else ""
    )

    a(_SEPARATOR)
    a("  Embedding Drift Monitor — Drift Report")
    if severity_label:
        a(severity_label)
    a(_SEPARATOR)
    a("")
    a(f"Reference: {report.embeddings_a_path}")
    a(f"Candidate: {report.embeddings_b_path}")
    a("")
    a(f"Corpus size:    {report.n_items:,} items")
    a(f"Dimensions:     A={report.dim_a}, B={report.dim_b}")
    a("")
    a("Warnings:")
    if report.warnings:
        for w in report.warnings:
            a(f"  {w}")
    else:
        a("  (none)")
    a("")

    # Neighbourhood Jaccard section
    jaccard_sev = report.metric_severities.get("jaccard")
    jaccard_hdr = (
        f"  Neighbourhood Stability (Jaccard)   [{jaccard_sev}]"
        if jaccard_sev
        else "  Neighbourhood Stability (Jaccard)"
    )
    a(_DIVIDER)
    a(jaccard_hdr)
    a(_DIVIDER)
    a("")
    for k in sorted(report.neighborhood_results):
        m = report.neighborhood_results[k]
        label = _jaccard_band(m.jaccard_mean)
        a(f"  k={k:3d}  |  mean = {m.jaccard_mean:.4f}   [{label}]")
    a("")

    # Rank correlation section
    a(_DIVIDER)
    a("  Neighbourhood Rank Correlation (Spearman)")
    a(_DIVIDER)
    a("")
    for k in sorted(report.neighborhood_results):
        m = report.neighborhood_results[k]
        if m.rank_correlation_mean != m.rank_correlation_mean:  # NaN check
            a(f"  k={k:3d}  |  mean = UNDEFINED")
        else:
            label = _rank_band(m.rank_correlation_mean)
            a(f"  k={k:3d}  |  mean = {m.rank_correlation_mean:.4f}   [{label}]")
    a("")

    # Distance distribution section
    if report.distance_metrics is not None:
        dm = report.distance_metrics
        a(_DIVIDER)
        a("  Distance Distribution Shift (KS Test)")
        a(_DIVIDER)
        a("")
        a(f"  KS statistic: {dm.ks_statistic:.4f}")
        a(f"  p-value:      {dm.ks_pvalue:.4f}")
        a(f"  Pairs used:   {dm.n_pairs_sampled:,}" + (" (sampled)" if dm.was_truncated else ""))
        if "ks_statistic" in report.metric_severities:
            a(f"  Severity:     {report.metric_severities['ks_statistic']}")
        a("")

    # Global geometry section
    if report.geometry_metrics is not None:
        gm = report.geometry_metrics
        a(_DIVIDER)
        a("  Global Geometry (Mantel Correlation)")
        a(_DIVIDER)
        a("")
        a(f"  Mantel r:     {gm.mantel_r:.4f}")
        a(f"  p-value:      {gm.mantel_pvalue:.4f}")
        a(f"  Pairs used:   {gm.n_pairs_sampled:,}" + (" (sampled)" if gm.was_truncated else ""))
        if "mantel_r" in report.metric_severities:
            a(f"  Severity:     {report.metric_severities['mantel_r']}")
        a("")

    # Cluster stability section
    if report.cluster_metrics is not None:
        cm = report.cluster_metrics
        a(_DIVIDER)
        a("  Cluster Membership Stability (HDBSCAN + ARI)")
        a(_DIVIDER)
        a("")
        a(f"  ARI:              {cm.ari:.4f}")
        a(f"  Min cluster size: {cm.min_cluster_size}")
        n_cl_a, n_no_a = cm.cluster_info_a.n_clusters, cm.cluster_info_a.n_noise
        n_cl_b, n_no_b = cm.cluster_info_b.n_clusters, cm.cluster_info_b.n_noise
        a(f"  Clusters in A:    {n_cl_a}  (noise: {n_no_a})")
        a(f"  Clusters in B:    {n_cl_b}  (noise: {n_no_b})")
        if len(cm.per_cluster_stability) > 0:
            mean_stab = float(cm.per_cluster_stability.mean())
            a(f"  Per-cluster mean stability: {mean_stab:.4f}")
        if "cluster_ari" in report.metric_severities:
            a(f"  Severity:         {report.metric_severities['cluster_ari']}")
        a("")

    # Hubness shift section
    if report.hubness_metrics is not None:
        hm = report.hubness_metrics
        a(_DIVIDER)
        a("  Hubness Shift (N_k Spearman Correlation)")
        a(_DIVIDER)
        a("")
        corr_str = (
            "UNDEFINED" if hm.hubness_correlation != hm.hubness_correlation
            else f"{hm.hubness_correlation:.4f}"
        )
        pval_str = (
            "UNDEFINED" if hm.hubness_pvalue != hm.hubness_pvalue
            else f"{hm.hubness_pvalue:.4f}"
        )
        a(f"  Correlation:  {corr_str}")
        a(f"  p-value:      {pval_str}")
        a(f"  k used:       {hm.k}")
        a(f"  Skewness A:   {hm.skewness_a:.4f}")
        a(f"  Skewness B:   {hm.skewness_b:.4f}")
        if "hubness_correlation" in report.metric_severities:
            a(f"  Severity:     {report.metric_severities['hubness_correlation']}")
        a("")

    # Interpretation
    a(_DIVIDER)
    a("  Interpretation")
    a(_DIVIDER)
    a("")
    k_values = sorted(report.neighborhood_results)
    k_ref = 10 if 10 in report.neighborhood_results else k_values[0]
    interp = _interpretation(report.neighborhood_results[k_ref])
    for para in textwrap.wrap(interp, width=60):
        a(para)
    a("")
    a(_SEPARATOR)

    return "\n".join(lines)


def _nan_to_none(value: float) -> float | None:
    """Convert NaN to None for JSON serialisation. Finite values pass through."""
    return None if value != value else value  # NaN check: NaN != NaN


def format_json_report(report: ReportData) -> str:
    """Format a drift report as a JSON string.

    Args:
        report: ReportData containing all metric results and metadata.

    Returns:
        A JSON string with all metric results and metadata.
    """
    neighborhood: dict[str, object] = {}
    k_values = sorted(report.neighborhood_results)
    for k in k_values:
        m = report.neighborhood_results[k]
        entry: dict[str, object] = {
            "jaccard_mean": m.jaccard_mean,
            "jaccard_std": m.jaccard_std,
            "rank_correlation_mean": _nan_to_none(m.rank_correlation_mean),
            "rank_correlation_std": _nan_to_none(m.rank_correlation_std),
            "rank_correlation_n_defined": m.rank_correlation_n_defined,
        }
        if report.include_per_point:
            entry["jaccard_per_point"] = m.jaccard_per_point.tolist()
            entry["rank_correlation_per_point"] = [
                None if (v != v) else v  # NaN → null
                for v in m.rank_correlation_per_point.tolist()
            ]
        neighborhood[str(k)] = entry

    metrics: dict[str, object] = {"neighborhood": {"k_values": k_values, "results": neighborhood}}

    if report.distance_metrics is not None:
        dm = report.distance_metrics
        metrics["distance_distribution"] = {
            "ks_statistic": dm.ks_statistic,
            "ks_pvalue": dm.ks_pvalue,
            "n_pairs_sampled": dm.n_pairs_sampled,
            "was_truncated": dm.was_truncated,
        }

    if report.geometry_metrics is not None:
        gm = report.geometry_metrics
        metrics["global_geometry"] = {
            "mantel_r": gm.mantel_r,
            "mantel_pvalue": gm.mantel_pvalue,
            "n_pairs_sampled": gm.n_pairs_sampled,
            "was_truncated": gm.was_truncated,
        }

    if report.cluster_metrics is not None:
        cm = report.cluster_metrics
        per_stab: list[float] | None = (
            cm.per_cluster_stability.tolist() if len(cm.per_cluster_stability) > 0 else None
        )
        metrics["cluster_stability"] = {
            "ari": cm.ari,
            "min_cluster_size": cm.min_cluster_size,
            "n_clusters_a": cm.cluster_info_a.n_clusters,
            "n_noise_a": cm.cluster_info_a.n_noise,
            "n_clusters_b": cm.cluster_info_b.n_clusters,
            "n_noise_b": cm.cluster_info_b.n_noise,
            "per_cluster_stability": per_stab,
        }

    if report.hubness_metrics is not None:
        hm = report.hubness_metrics
        metrics["hubness_shift"] = {
            "hubness_correlation": _nan_to_none(hm.hubness_correlation),
            "hubness_pvalue": _nan_to_none(hm.hubness_pvalue),
            "k": hm.k,
            "skewness_a": hm.skewness_a,
            "skewness_b": hm.skewness_b,
        }
        if report.include_per_point:
            metrics["hubness_shift"]["nk_a"] = hm.nk_a.tolist()  # type: ignore[index]
            metrics["hubness_shift"]["nk_b"] = hm.nk_b.tolist()  # type: ignore[index]

    doc: dict[str, object] = {
        "version": "3.0",
        "reference": report.embeddings_a_path,
        "candidate": report.embeddings_b_path,
        "corpus": {
            "n_items": report.n_items,
            "dim_a": report.dim_a,
            "dim_b": report.dim_b,
        },
        "warnings": report.warnings,
        "overall_severity": (
            str(report.overall_severity) if report.overall_severity is not None else None
        ),
        "metric_severities": {k: str(v) for k, v in report.metric_severities.items()},
        "metrics": metrics,
    }

    return json.dumps(doc, indent=2, allow_nan=False)


