"""Report formatters: text, JSON, and Markdown output for EDM drift reports."""

import json
import textwrap
from dataclasses import dataclass, field
from datetime import date

from edm import __version__ as _edm_version
from edm.analysis.drift_regions import DriftRegionAnalysis
from edm.analysis.recommendations import Recommendation
from edm.analysis.severity import Severity
from edm.io.labels import LabelData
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
        region_analysis: Per-region drift breakdown, or None if no labels provided.
        recommendation: Deployment recommendation, or None if not computed.
        label_data: Label metadata, or None if no labels were provided.
        overall_severity: Aggregated worst-case severity, or None if not classified.
        metric_severities: Per-metric severity dict.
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
    region_analysis: DriftRegionAnalysis | None = None
    recommendation: Recommendation | None = None
    label_data: LabelData | None = None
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


_MAX_LABEL_DISPLAY_CHARS = 100
_MAX_MARKDOWN_REGIONS = 20


def _truncate_label(text: str, max_len: int = _MAX_LABEL_DISPLAY_CHARS) -> str:
    """Truncate a label to max_len characters, appending '...' if needed.

    Args:
        text: The label string.
        max_len: Maximum character length before truncation.

    Returns:
        The original string if short enough, otherwise a truncated version
        ending in '...'.
    """
    if len(text) > max_len:
        return text[: max_len - 3] + "..."
    return text


def _escape_markdown(text: str) -> str:
    """Escape markdown-special characters in user-supplied text.

    Args:
        text: Raw user-supplied string (label, metadata value, etc.).

    Returns:
        A string safe for inclusion in a markdown document.
    """
    for char in r"\`*_{}[]()#+-.!|":
        text = text.replace(char, f"\\{char}")
    return text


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

    # Drift regions section
    if report.region_analysis is not None:
        ra = report.region_analysis
        a(_DIVIDER)
        a(f"  Drift Regions (k={ra.primary_k})  —  {ra.n_affected} of {ra.n_regions} affected")
        a(_DIVIDER)
        a("")
        hdr = f"  {'Region':<30}  {'Items':>6}  {'Jaccard':>8}  {'Rank r':>8}  {'Sev'}"
        a(hdr)
        a("  " + "-" * (len(hdr) - 2))
        for r in ra.regions:
            label_trunc = _truncate_label(r.label, 30)
            rc_str = (
                "      N/A"
                if r.rank_correlation_mean != r.rank_correlation_mean
                else f"{r.rank_correlation_mean:8.4f}"
            )
            a(
                f"  {label_trunc:<30}  {r.n_items:>6,}  "
                f"{r.jaccard_mean:8.4f}  {rc_str}  {r.severity}"
            )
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

    # Recommendation section
    if report.recommendation is not None:
        rec = report.recommendation
        a(_DIVIDER)
        a(f"  Recommendation: {rec.action}")
        a(_DIVIDER)
        a("")
        for para in textwrap.wrap(rec.details, width=60):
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
        "version": "4.0",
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

    if report.region_analysis is not None:
        ra = report.region_analysis
        doc["regions"] = {
            "primary_k": ra.primary_k,
            "n_regions": ra.n_regions,
            "n_affected": ra.n_affected,
            "most_affected_label": ra.most_affected_label,
            "details": [
                {
                    "label": r.label,
                    "n_items": r.n_items,
                    "jaccard_mean": r.jaccard_mean,
                    "rank_correlation_mean": _nan_to_none(r.rank_correlation_mean),
                    "severity": str(r.severity),
                }
                for r in ra.regions
            ],
        }

    if report.recommendation is not None:
        rec = report.recommendation
        doc["recommendation"] = {
            "action": rec.action,
            "summary": rec.summary,
            "details": rec.details,
            "affected_regions": rec.affected_regions,
        }

    return json.dumps(doc, indent=2, allow_nan=False)


def format_markdown_report(report: ReportData) -> str:
    """Format a complete drift report as a Markdown document.

    Follows the datasculptures document format with a metadata table,
    per-metric sections with severity indicators, optional region analysis,
    recommendation, and methodology footer.

    Args:
        report: ReportData containing all metric results and metadata.

    Returns:
        A Markdown string suitable for sharing as a standalone document.
    """
    lines: list[str] = []
    a = lines.append

    overall_str = str(report.overall_severity) if report.overall_severity is not None else "—"
    rec_action = report.recommendation.action if report.recommendation is not None else "—"

    # Title and metadata table
    a("# Embedding Drift Monitor — Report")
    a("")
    a("| Field | Value |")
    a("|-------|-------|")
    a(f"| Reference | {_escape_markdown(report.embeddings_a_path)} |")
    a(f"| Candidate | {_escape_markdown(report.embeddings_b_path)} |")
    a(f"| Corpus size | {report.n_items:,} items |")
    a(f"| Dimensions | A={report.dim_a}, B={report.dim_b} |")
    a(f"| EDM version | {_edm_version} |")
    a(f"| Date | {date.today().isoformat()} |")
    a("")

    # Overall summary
    a(f"## Overall: {overall_str} — {rec_action}")
    a("")
    if report.recommendation is not None:
        a(report.recommendation.details)
    a("")

    # Neighbourhood stability table
    a("## Neighbourhood Stability")
    a("")
    a("| k | Jaccard mean | Severity |")
    a("|---|-------------|----------|")
    for k in sorted(report.neighborhood_results):
        m = report.neighborhood_results[k]
        sev = report.metric_severities.get("jaccard", "—")
        a(f"| {k} | {m.jaccard_mean:.4f} | {sev} |")
    a("")

    # Neighbourhood rank correlation table
    a("## Neighbourhood Rank Correlation")
    a("")
    a("| k | Spearman mean | Severity |")
    a("|---|--------------|----------|")
    for k in sorted(report.neighborhood_results):
        m = report.neighborhood_results[k]
        rc_str = (
            "UNDEFINED"
            if m.rank_correlation_mean != m.rank_correlation_mean
            else f"{m.rank_correlation_mean:.4f}"
        )
        sev = report.metric_severities.get("rank_correlation", "—")
        a(f"| {k} | {rc_str} | {sev} |")
    a("")

    # Distance distribution
    if report.distance_metrics is not None:
        dm = report.distance_metrics
        ks_sev = report.metric_severities.get("ks_statistic", "—")
        a("## Distance Distribution")
        a("")
        a("| Metric | Value | Severity |")
        a("|--------|-------|----------|")
        a(f"| KS statistic | {dm.ks_statistic:.4f} | {ks_sev} |")
        a(f"| p-value | {dm.ks_pvalue:.4f} | — |")
        pairs_note = " (sampled)" if dm.was_truncated else ""
        a(f"| Pairs used | {dm.n_pairs_sampled:,}{pairs_note} | — |")
        a("")

    # Global geometry
    if report.geometry_metrics is not None:
        gm = report.geometry_metrics
        mr_sev = report.metric_severities.get("mantel_r", "—")
        a("## Global Geometry")
        a("")
        a(f"Mantel correlation: {gm.mantel_r:.4f} — **{mr_sev}**")
        a("")
        pairs_note = " (sampled)" if gm.was_truncated else ""
        a(f"p-value: {gm.mantel_pvalue:.4f} · Pairs: {gm.n_pairs_sampled:,}{pairs_note}")
        a("")

    # Cluster membership
    if report.cluster_metrics is not None:
        cm = report.cluster_metrics
        ari_sev = report.metric_severities.get("cluster_ari", "—")
        a("## Cluster Membership")
        a("")
        a(f"Adjusted Rand Index: {cm.ari:.4f} — **{ari_sev}**")
        a("")
        n_cl_a, n_no_a = cm.cluster_info_a.n_clusters, cm.cluster_info_a.n_noise
        n_cl_b, n_no_b = cm.cluster_info_b.n_clusters, cm.cluster_info_b.n_noise
        a(f"Reference: {n_cl_a} clusters ({n_no_a} noise). "
          f"Candidate: {n_cl_b} clusters ({n_no_b} noise).")
        a("")

    # Hubness
    if report.hubness_metrics is not None:
        hm = report.hubness_metrics
        hub_sev = report.metric_severities.get("hubness_correlation", "—")
        corr_str = (
            "UNDEFINED"
            if hm.hubness_correlation != hm.hubness_correlation
            else f"{hm.hubness_correlation:.4f}"
        )
        a("## Hubness")
        a("")
        a(f"Hub correlation (k={hm.k}): {corr_str} — **{hub_sev}**")
        a("")
        a(f"Skewness — reference: {hm.skewness_a:.4f} · candidate: {hm.skewness_b:.4f}")
        a("")

    # Drift regions
    if report.region_analysis is not None:
        ra = report.region_analysis
        a("## Drift Regions")
        a("")
        displayed = ra.regions[:_MAX_MARKDOWN_REGIONS]
        if ra.n_regions > _MAX_MARKDOWN_REGIONS:
            a(
                f"Showing {_MAX_MARKDOWN_REGIONS} of {ra.n_regions} regions "
                f"(most affected first)."
            )
            a("")
        a(f"| Region | Items | Jaccard (k={ra.primary_k}) | Rank corr. | Severity |")
        a("|--------|-------|---------------|------------|----------|")
        for r in displayed:
            rc_str = (
                "N/A"
                if r.rank_correlation_mean != r.rank_correlation_mean
                else f"{r.rank_correlation_mean:.4f}"
            )
            label_cell = _escape_markdown(_truncate_label(r.label))
            a(
                f"| {label_cell} "
                f"| {r.n_items:,} "
                f"| {r.jaccard_mean:.4f} "
                f"| {rc_str} "
                f"| {r.severity} |"
            )
        a("")
        a(f"{ra.n_affected} of {ra.n_regions} regions show elevated drift.")
        a("")

    # Recommendation
    if report.recommendation is not None:
        rec = report.recommendation
        a("## Recommendation")
        a("")
        a(f"**{rec.action}**")
        a("")
        a(rec.details)
        if rec.affected_regions:
            a("")
            escaped = [_escape_markdown(lbl) for lbl in rec.affected_regions]
            a("Affected regions: " + ", ".join(f"'{e}'" for e in escaped))
        a("")

    # Methodology
    a("## Methodology")
    a("")
    a(
        "EDM computes a six-metric battery comparing local neighbourhood structure, "
        "pairwise distance distributions, cluster membership, global geometry, and "
        "hub centrality between two embedding spaces over the same corpus. "
        "Severity thresholds are configurable via `.edm.toml`. "
        "For full methodology, see the EDM documentation at datasculptures.com."
    )
    a("")

    # Footer
    a("---")
    a("")
    a(f"*Generated by EDM v{_edm_version} — datasculptures.com*")

    return "\n".join(lines)
