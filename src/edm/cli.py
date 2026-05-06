"""Command-line interface for EDM — orchestration only."""

import json
import sys
from pathlib import Path
from typing import Any

import click
import numpy as np

from edm import __version__
from edm.analysis.drift_regions import DriftRegionAnalysis, RegionMetrics, compute_drift_regions
from edm.analysis.recommendations import Recommendation, generate_recommendation
from edm.analysis.severity import Severity, aggregate_severity, classify_severity
from edm.config.thresholds import load_thresholds
from edm.core.knn import compute_knn, compute_knn_multi_k
from edm.core.sampling import sample_indices
from edm.core.validation import DegenerateInputError, ShapeMismatchError, validate_embedding_pair
from edm.io.exporters import (
    ReportData,
    _jaccard_band,
    format_json_report,
    format_markdown_report,
    format_text_report,
)
from edm.io.labels import LabelData, build_label_data, load_labels, load_metadata
from edm.io.loaders import load_embeddings
from edm.metrics.cluster import ClusterInfo, ClusterStabilityMetrics, compute_cluster_stability
from edm.metrics.distance import (
    DistanceDistributionMetrics,
    GlobalGeometryMetrics,
    compute_distance_distribution_shift,
    compute_global_geometry,
)
from edm.metrics.hubness import HubnessMetrics, compute_hubness_shift
from edm.metrics.neighborhood import NeighborhoodMetrics, compute_neighborhood_metrics

_EXIT_GENERAL = 1
_EXIT_INVALID = 2
_EXIT_PATH_SIZE = 3
_EXIT_SHAPE_MISMATCH = 10
_EXIT_DEGENERATE = 11

_DEFAULT_K = "5,10,25,50"


def _parse_k_values(k_str: str) -> list[int]:
    """Parse and validate a comma-separated list of k values.

    Args:
        k_str: Comma-separated integer string, e.g. "5,10,25,50".

    Returns:
        Sorted list of unique positive integers.

    Raises:
        click.BadParameter: If any value is non-positive or not an integer.
    """
    try:
        values = [int(v.strip()) for v in k_str.split(",") if v.strip()]
    except ValueError:
        raise click.BadParameter(  # noqa: B904
            f"Invalid k values: '{k_str}'. Must be comma-separated integers."
        )

    if not values:
        raise click.BadParameter("At least one k value is required.")

    bad = [v for v in values if v < 1]
    if bad:
        raise click.BadParameter(f"k values must be >= 1; got: {bad}.")

    return sorted(set(values))


def _emit(message: str, quiet: bool) -> None:
    """Write a progress message to stderr unless quiet.

    Args:
        message: The message to write.
        quiet: If True, suppress output.
    """
    if not quiet:
        click.echo(message, err=True)


def _write_output(text: str, output_path: str | None, quiet: bool) -> None:
    """Write formatted output to a file or stdout.

    Args:
        text: The formatted report string.
        output_path: File path to write to, or None for stdout.
        quiet: Suppresses the confirmation message when writing to a file.
    """
    if output_path is not None:
        Path(output_path).write_text(text, encoding="utf-8")
        _emit(f"Report written to {Path(output_path).name}.", quiet)
    else:
        click.echo(text)


def _json_to_report_data(doc: dict[str, Any]) -> ReportData:
    """Reconstruct a ReportData from a parsed EDM JSON document.

    Best-effort reconstruction: fields not present in the JSON (e.g. cluster
    labels arrays) are replaced with empty numpy arrays or None. Per-point
    arrays are reconstructed when present.

    Args:
        doc: Parsed JSON dict from a previous `edm compare --format json` run.

    Returns:
        A ReportData suitable for passing to any format function.

    Raises:
        ValueError: If the document is missing required top-level keys.
    """
    try:
        corpus = doc["corpus"]
        metrics = doc["metrics"]
        neighborhood_raw = metrics["neighborhood"]
    except KeyError as exc:
        raise ValueError(f"JSON results file is missing required key: {exc}") from exc

    # Reconstruct NeighborhoodMetrics
    neighborhood_results: dict[int, NeighborhoodMetrics] = {}
    for k_str, entry in neighborhood_raw.get("results", {}).items():
        k = int(k_str)
        j_pp_raw = entry.get("jaccard_per_point", [])
        rc_pp_raw = entry.get("rank_correlation_per_point", [])
        j_pp = np.array(j_pp_raw, dtype=np.float64)
        rc_pp = np.array(
            [float("nan") if v is None else float(v) for v in rc_pp_raw],
            dtype=np.float64,
        )
        rc_mean_raw = entry.get("rank_correlation_mean")
        rc_std_raw = entry.get("rank_correlation_std")
        neighborhood_results[k] = NeighborhoodMetrics(
            k=k,
            jaccard_mean=float(entry["jaccard_mean"]),
            jaccard_std=float(entry["jaccard_std"]),
            jaccard_per_point=j_pp,
            rank_correlation_mean=(
                float("nan") if rc_mean_raw is None else float(rc_mean_raw)
            ),
            rank_correlation_std=(
                float("nan") if rc_std_raw is None else float(rc_std_raw)
            ),
            rank_correlation_per_point=rc_pp,
            rank_correlation_n_defined=int(entry.get("rank_correlation_n_defined", 0)),
        )

    # Reconstruct optional metric objects
    distance_metrics: DistanceDistributionMetrics | None = None
    dd = metrics.get("distance_distribution")
    if dd is not None:
        distance_metrics = DistanceDistributionMetrics(
            ks_statistic=float(dd["ks_statistic"]),
            ks_pvalue=float(dd["ks_pvalue"]),
            n_pairs_sampled=int(dd["n_pairs_sampled"]),
            was_truncated=bool(dd["was_truncated"]),
        )

    geometry_metrics: GlobalGeometryMetrics | None = None
    gg = metrics.get("global_geometry")
    if gg is not None:
        geometry_metrics = GlobalGeometryMetrics(
            mantel_r=float(gg["mantel_r"]),
            mantel_pvalue=float(gg["mantel_pvalue"]),
            n_pairs_sampled=int(gg["n_pairs_sampled"]),
            was_truncated=bool(gg["was_truncated"]),
        )

    cluster_metrics: ClusterStabilityMetrics | None = None
    cs = metrics.get("cluster_stability")
    if cs is not None:
        empty_labels = np.empty(0, dtype=np.int64)
        info_a = ClusterInfo(
            n_clusters=int(cs["n_clusters_a"]),
            n_noise=int(cs["n_noise_a"]),
            labels=empty_labels,
        )
        info_b = ClusterInfo(
            n_clusters=int(cs["n_clusters_b"]),
            n_noise=int(cs["n_noise_b"]),
            labels=empty_labels,
        )
        per_stab_raw = cs.get("per_cluster_stability") or []
        cluster_metrics = ClusterStabilityMetrics(
            ari=float(cs["ari"]),
            cluster_info_a=info_a,
            cluster_info_b=info_b,
            min_cluster_size=int(cs["min_cluster_size"]),
            per_cluster_stability=np.array(per_stab_raw, dtype=np.float64),
        )

    hubness_metrics: HubnessMetrics | None = None
    hs = metrics.get("hubness_shift")
    if hs is not None:
        hc_raw = hs.get("hubness_correlation")
        hp_raw = hs.get("hubness_pvalue")
        nk_a_raw = hs.get("nk_a", [])
        nk_b_raw = hs.get("nk_b", [])
        hubness_metrics = HubnessMetrics(
            hubness_correlation=(
                float("nan") if hc_raw is None else float(hc_raw)
            ),
            hubness_pvalue=float("nan") if hp_raw is None else float(hp_raw),
            nk_a=np.array(nk_a_raw, dtype=np.int64),
            nk_b=np.array(nk_b_raw, dtype=np.int64),
            k=int(hs["k"]),
            skewness_a=float(hs["skewness_a"]),
            skewness_b=float(hs["skewness_b"]),
        )

    # Reconstruct region analysis
    region_analysis: DriftRegionAnalysis | None = None
    reg = doc.get("regions")
    if reg is not None:
        regions = [
            RegionMetrics(
                label=str(r["label"]),
                n_items=int(r["n_items"]),
                jaccard_mean=float(r["jaccard_mean"]),
                rank_correlation_mean=(
                    float("nan")
                    if r.get("rank_correlation_mean") is None
                    else float(r["rank_correlation_mean"])
                ),
                severity=Severity(r["severity"]),
            )
            for r in reg.get("details", [])
        ]
        region_analysis = DriftRegionAnalysis(
            regions=regions,
            primary_k=int(reg["primary_k"]),
            n_regions=int(reg["n_regions"]),
            n_affected=int(reg["n_affected"]),
            most_affected_label=reg.get("most_affected_label"),
        )

    # Reconstruct recommendation
    recommendation: Recommendation | None = None
    rec = doc.get("recommendation")
    if rec is not None:
        recommendation = Recommendation(
            action=str(rec["action"]),
            summary=str(rec["summary"]),
            details=str(rec["details"]),
            affected_regions=list(rec.get("affected_regions", [])),
        )

    # Reconstruct severities
    overall_sev_raw = doc.get("overall_severity")
    overall_severity: Severity | None = (
        Severity(overall_sev_raw) if overall_sev_raw is not None else None
    )
    metric_severities: dict[str, Severity] = {
        k: Severity(v) for k, v in doc.get("metric_severities", {}).items()
    }

    return ReportData(
        embeddings_a_path=str(doc.get("reference", "")),
        embeddings_b_path=str(doc.get("candidate", "")),
        n_items=int(corpus.get("n_items", 0)),
        dim_a=int(corpus.get("dim_a", 0)),
        dim_b=int(corpus.get("dim_b", 0)),
        warnings=list(doc.get("warnings", [])),
        neighborhood_results=neighborhood_results,
        distance_metrics=distance_metrics,
        geometry_metrics=geometry_metrics,
        cluster_metrics=cluster_metrics,
        hubness_metrics=hubness_metrics,
        region_analysis=region_analysis,
        recommendation=recommendation,
        overall_severity=overall_severity,
        metric_severities=metric_severities,
        include_per_point=False,
    )


@click.group()
@click.version_option(version=__version__, prog_name="edm")
def main() -> None:
    """Embedding Drift Monitor — quantify drift between embedding spaces."""


@main.command()
@click.argument("embeddings_a", type=click.Path(exists=True, dir_okay=False))
@click.argument("embeddings_b", type=click.Path(exists=True, dir_okay=False))
@click.option(
    "-k",
    "--k-values",
    "k_values_str",
    default=_DEFAULT_K,
    show_default=True,
    help="Comma-separated k values for neighbourhood analysis (e.g. '5,10,25').",
)
@click.option(
    "-o",
    "--output",
    "output_path",
    type=click.Path(dir_okay=False),
    default=None,
    help="Write output to this file instead of stdout.",
)
@click.option(
    "-q",
    "--quiet",
    is_flag=True,
    help="Suppress progress messages on stderr.",
)
@click.option(
    "-f",
    "--format",
    "output_format",
    type=click.Choice(["text", "json", "markdown"], case_sensitive=False),
    default="text",
    show_default=True,
    help="Report format: text (human-readable), json (machine-readable), or markdown.",
)
@click.option(
    "--sample-size",
    default=5000,
    show_default=True,
    help="Max pairs sampled for distance/geometry metrics. Use 0 for all pairs.",
)
@click.option(
    "--seed",
    default=0,
    show_default=True,
    help="RNG seed for deterministic pair sampling.",
)
@click.option(
    "--include-per-point",
    is_flag=True,
    help="Embed per-point arrays in JSON output (required for identify-regions).",
)
@click.option(
    "--config",
    "config_path",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help="TOML file with custom severity thresholds (see .edm.toml format).",
)
@click.option(
    "--no-distance",
    is_flag=True,
    help="Skip the KS distance-distribution metric.",
)
@click.option(
    "--no-geometry",
    is_flag=True,
    help="Skip the Mantel global-geometry metric.",
)
@click.option(
    "--no-clusters",
    is_flag=True,
    help="Skip the HDBSCAN cluster-stability metric.",
)
@click.option(
    "--no-hubs",
    is_flag=True,
    help="Skip the hubness N_k shift metric.",
)
@click.option(
    "--min-cluster-size",
    default=5,
    show_default=True,
    help="Minimum cluster size for HDBSCAN (must be >= 2).",
)
@click.option(
    "-l",
    "--labels",
    "labels_path",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help="Labels file — one label per line, in corpus row order.",
)
@click.option(
    "-m",
    "--metadata",
    "metadata_path",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help="Metadata file (.csv or .json) with per-item attributes.",
)
@click.option(
    "--exclude-nan",
    "exclude_nan",
    is_flag=True,
    help="Drop rows containing NaN or Inf from both matrices before analysis.",
)
@click.option(
    "--force",
    is_flag=True,
    help="Overwrite existing output file without prompting.",
)
def compare(
    embeddings_a: str,
    embeddings_b: str,
    k_values_str: str,
    output_path: str | None,
    quiet: bool,
    output_format: str,
    sample_size: int,
    seed: int,
    include_per_point: bool,
    config_path: str | None,
    no_distance: bool,
    no_geometry: bool,
    no_clusters: bool,
    no_hubs: bool,
    min_cluster_size: int,
    labels_path: str | None,
    metadata_path: str | None,
    exclude_nan: bool,
    force: bool,
) -> None:
    """Compare two embedding matrices and report drift metrics."""
    try:
        k_values = _parse_k_values(k_values_str)
    except click.BadParameter as exc:
        click.echo(f"Error: {exc}", err=True)
        sys.exit(_EXIT_INVALID)

    if output_path is not None and not force:
        out = Path(output_path)
        if out.exists():
            click.echo(
                f"Error: Output file '{out.name}' already exists. "
                f"Remove it or use --force to overwrite.",
                err=True,
            )
            sys.exit(_EXIT_INVALID)

    thresholds = load_thresholds(Path(config_path) if config_path is not None else None)

    try:
        _emit("Loading embeddings...", quiet)
        a_arr = load_embeddings(embeddings_a)
        b_arr = load_embeddings(embeddings_b)

        # NaN/Inf row exclusion (before validation so val_report reflects clean data)
        excluded_indices: list[int] = []
        if exclude_nan:
            nan_mask_a = ~np.all(np.isfinite(a_arr), axis=1)
            nan_mask_b = ~np.all(np.isfinite(b_arr), axis=1)
            bad = np.where(nan_mask_a | nan_mask_b)[0]
            if len(bad) > 0:
                excluded_indices = bad.tolist()
                shown = excluded_indices[:10]
                suffix = " (showing first 10)" if len(excluded_indices) > 10 else ""
                click.echo(
                    f"Warning: Excluding {len(excluded_indices)} rows with NaN/Inf "
                    f"values{suffix}: {shown}",
                    err=True,
                )
                keep = np.setdiff1d(np.arange(len(a_arr)), bad)
                a_arr = a_arr[keep]
                b_arr = b_arr[keep]

        _emit("Validating...", quiet)
        val_report = validate_embedding_pair(a_arr, b_arr)

        n_items = val_report.n_items
        k_max = max(k_values)
        if k_max >= n_items:
            click.echo(
                f"Error: k={k_max} >= n_items={n_items}. "
                f"Reduce --k-values or use a larger corpus.",
                err=True,
            )
            sys.exit(_EXIT_INVALID)

        _emit(f"Computing k-NN (k={k_max})...", quiet)
        knn_a = compute_knn_multi_k(a_arr, k_values)
        knn_b = compute_knn_multi_k(b_arr, k_values)

        _emit("Computing neighbourhood metrics...", quiet)
        neighborhood_results = {
            k: compute_neighborhood_metrics(knn_a[k], knn_b[k]) for k in k_values
        }

        distance_metrics = None
        geometry_metrics = None

        if not no_distance or not no_geometry:
            _emit("Sampling pairs for distance metrics...", quiet)
            sampling = sample_indices(n_items, max_pairs=sample_size, seed=seed)

            if not no_distance:
                _emit("Computing distance distribution shift (KS)...", quiet)
                distance_metrics = compute_distance_distribution_shift(
                    a_arr, b_arr, sampling
                )

            if not no_geometry:
                _emit("Computing global geometry (Mantel)...", quiet)
                geometry_metrics = compute_global_geometry(a_arr, b_arr, sampling)

        cluster_metrics = None
        if not no_clusters:
            estimated_gb = n_items * n_items * 8 / 1e9
            if estimated_gb > 4.0:
                click.echo(
                    f"Warning: cluster analysis on {n_items:,} items may require "
                    f"~{estimated_gb:.1f} GB RAM. Use --no-clusters to skip.",
                    err=True,
                )
            _emit("Computing cluster stability (HDBSCAN)...", quiet)
            cluster_metrics = compute_cluster_stability(
                a_arr, b_arr, min_cluster_size=min_cluster_size
            )

        hubness_metrics = None
        if not no_hubs:
            _emit("Computing hubness shift...", quiet)
            k_hub = sorted(knn_a)[-1]
            hubness_metrics = compute_hubness_shift(knn_a[k_hub], knn_b[k_hub])

        # Load labels and metadata
        # When --exclude-nan was used, load against the original count and slice.
        label_data: LabelData | None = None
        if labels_path is not None:
            _emit("Loading labels...", quiet)
            original_n = n_items + len(excluded_indices)
            raw_labels = load_labels(labels_path, expected_n=original_n)
            if excluded_indices:
                keep = np.setdiff1d(np.arange(original_n), np.array(excluded_indices))
                raw_labels = raw_labels[keep]
            meta: dict[str, Any] | None = None
            if metadata_path is not None:
                _emit("Loading metadata...", quiet)
                meta = load_metadata(metadata_path, expected_n=n_items)
            label_data = build_label_data(raw_labels, metadata=meta)

        # Classify severities
        metric_severities: dict[str, object] = {}
        k_sev = sorted(neighborhood_results)[-1]
        nm = neighborhood_results[k_sev]
        if "jaccard" in thresholds:
            metric_severities["jaccard"] = classify_severity(
                nm.jaccard_mean, thresholds["jaccard"]
            )
        rank_r = nm.rank_correlation_mean
        if "rank_correlation" in thresholds and rank_r == rank_r:  # NaN check
            metric_severities["rank_correlation"] = classify_severity(
                rank_r, thresholds["rank_correlation"]
            )
        if distance_metrics is not None and "ks_statistic" in thresholds:
            metric_severities["ks_statistic"] = classify_severity(
                distance_metrics.ks_statistic, thresholds["ks_statistic"]
            )
        if geometry_metrics is not None and "mantel_r" in thresholds:
            metric_severities["mantel_r"] = classify_severity(
                geometry_metrics.mantel_r, thresholds["mantel_r"]
            )
        if cluster_metrics is not None and "cluster_ari" in thresholds:
            metric_severities["cluster_ari"] = classify_severity(
                cluster_metrics.ari, thresholds["cluster_ari"]
            )
        hub_corr = hubness_metrics.hubness_correlation if hubness_metrics is not None else None
        if (
            hub_corr is not None
            and hub_corr == hub_corr  # NaN check
            and "hubness_correlation" in thresholds
        ):
            metric_severities["hubness_correlation"] = classify_severity(
                hub_corr, thresholds["hubness_correlation"]
            )

        typed_severities: dict[str, Severity] = {
            k: v for k, v in metric_severities.items() if isinstance(v, Severity)
        }
        overall = aggregate_severity(list(typed_severities.values()))

        # Region analysis
        region_analysis: DriftRegionAnalysis | None = None
        if label_data is not None:
            _emit("Computing drift regions...", quiet)
            k_region = 10 if 10 in neighborhood_results else sorted(neighborhood_results)[0]
            region_analysis = compute_drift_regions(
                label_data.labels,
                neighborhood_results[k_region],
                thresholds,
                primary_k=k_region,
            )

        # Recommendation (always generated)
        recommendation = generate_recommendation(
            overall, typed_severities, region_analysis
        )

        _emit("Generating report...", quiet)
        report_data = ReportData(
            embeddings_a_path=Path(embeddings_a).name,
            embeddings_b_path=Path(embeddings_b).name,
            n_items=val_report.n_items,
            dim_a=val_report.dim_a,
            dim_b=val_report.dim_b,
            warnings=val_report.warnings,
            neighborhood_results=neighborhood_results,
            distance_metrics=distance_metrics,
            geometry_metrics=geometry_metrics,
            cluster_metrics=cluster_metrics,
            hubness_metrics=hubness_metrics,
            region_analysis=region_analysis,
            recommendation=recommendation,
            label_data=label_data,
            overall_severity=overall,
            metric_severities=typed_severities,
            include_per_point=include_per_point,
        )

        if output_format == "json":
            text = format_json_report(report_data)
        elif output_format == "markdown":
            text = format_markdown_report(report_data)
        else:
            text = format_text_report(report_data)

    except FileNotFoundError as exc:
        click.echo(f"Error: {exc}", err=True)
        sys.exit(_EXIT_INVALID)
    except ShapeMismatchError as exc:
        click.echo(f"Error: {exc}", err=True)
        sys.exit(_EXIT_SHAPE_MISMATCH)
    except DegenerateInputError as exc:
        click.echo(f"Error: {exc}", err=True)
        sys.exit(_EXIT_DEGENERATE)
    except ValueError as exc:
        click.echo(f"Error: {exc}", err=True)
        sys.exit(_EXIT_INVALID)

    _write_output(text, output_path, quiet)


@main.command()
@click.argument("embeddings_a", type=click.Path(exists=True, dir_okay=False))
@click.argument("embeddings_b", type=click.Path(exists=True, dir_okay=False))
def quick(embeddings_a: str, embeddings_b: str) -> None:
    """Fast drift check: neighbourhood stability at k=10 only."""
    try:
        a_arr = load_embeddings(embeddings_a)
        b_arr = load_embeddings(embeddings_b)
        val_report = validate_embedding_pair(a_arr, b_arr)

        if val_report.n_items <= 10:
            click.echo(
                f"Error: n_items={val_report.n_items} is too small for k=10.",
                err=True,
            )
            sys.exit(_EXIT_INVALID)

        knn_a = compute_knn(a_arr, k=10)
        knn_b = compute_knn(b_arr, k=10)
        m = compute_neighborhood_metrics(knn_a, knn_b)
        label = _jaccard_band(m.jaccard_mean)
        click.echo(f"Neighbourhood stability (k=10): {m.jaccard_mean:.4f} [{label}]")

    except FileNotFoundError as exc:
        click.echo(f"Error: {exc}", err=True)
        sys.exit(_EXIT_INVALID)
    except ShapeMismatchError as exc:
        click.echo(f"Error: {exc}", err=True)
        sys.exit(_EXIT_SHAPE_MISMATCH)
    except ValueError as exc:
        click.echo(f"Error: {exc}", err=True)
        sys.exit(_EXIT_INVALID)


@main.command()
@click.argument("json_results", type=click.Path(exists=True, dir_okay=False))
@click.option(
    "-f",
    "--format",
    "output_format",
    type=click.Choice(["text", "markdown"], case_sensitive=False),
    default="markdown",
    show_default=True,
    help="Report format: text (human-readable) or markdown.",
)
@click.option(
    "-o",
    "--output",
    type=click.Path(dir_okay=False),
    default=None,
    help="Write output to this file instead of stdout.",
)
@click.option(
    "--force",
    is_flag=True,
    help="Overwrite existing output file without prompting.",
)
def report(json_results: str, output_format: str, output: str | None, force: bool) -> None:
    """Generate a formatted report from saved JSON results.

    Converts the JSON output of a previous `edm compare --format json` run
    to text or markdown format.
    """
    if output is not None and not force and Path(output).exists():
        click.echo(
            f"Error: Output file '{Path(output).name}' already exists. "
            f"Remove it or use --force to overwrite.",
            err=True,
        )
        sys.exit(_EXIT_INVALID)

    try:
        raw = Path(json_results).read_text(encoding="utf-8")
        doc = json.loads(raw)
    except json.JSONDecodeError as exc:
        click.echo(f"Error: JSON results file is not valid JSON: {exc}", err=True)
        sys.exit(_EXIT_INVALID)

    try:
        report_data = _json_to_report_data(doc)
    except ValueError as exc:
        click.echo(f"Error: {exc}", err=True)
        sys.exit(_EXIT_INVALID)

    text = (
        format_markdown_report(report_data)
        if output_format == "markdown"
        else format_text_report(report_data)
    )
    _write_output(text, output, quiet=False)


@main.command(name="identify-regions")
@click.argument("json_results", type=click.Path(exists=True, dir_okay=False))
@click.option(
    "-l",
    "--labels",
    "labels_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False),
    help="Labels file — one label per line, in corpus row order.",
)
@click.option(
    "-o",
    "--output",
    type=click.Path(dir_okay=False),
    default=None,
    help="Write output to this file instead of stdout.",
)
@click.option(
    "-f",
    "--format",
    "output_format",
    type=click.Choice(["text", "json", "markdown"], case_sensitive=False),
    default="text",
    show_default=True,
    help="Report format: text, json, or markdown.",
)
@click.option(
    "--force",
    is_flag=True,
    help="Overwrite existing output file without prompting.",
)
def identify_regions(
    json_results: str,
    labels_path: str,
    output: str | None,
    output_format: str,
    force: bool,
) -> None:
    """Identify drift regions from saved comparison results and a labels file.

    Loads per-point scores from a JSON results file (requires
    --include-per-point to have been used during compare), applies labels,
    computes per-region metrics, and outputs a region-focused report.
    """
    if output is not None and not force and Path(output).exists():
        click.echo(
            f"Error: Output file '{Path(output).name}' already exists. "
            f"Remove it or use --force to overwrite.",
            err=True,
        )
        sys.exit(_EXIT_INVALID)

    try:
        raw = Path(json_results).read_text(encoding="utf-8")
        doc = json.loads(raw)
    except json.JSONDecodeError as exc:
        click.echo(f"Error: JSON results file is not valid JSON: {exc}", err=True)
        sys.exit(_EXIT_INVALID)

    try:
        report_data = _json_to_report_data(doc)
    except ValueError as exc:
        click.echo(f"Error: {exc}", err=True)
        sys.exit(_EXIT_INVALID)

    # Verify per-point arrays are present
    if not report_data.neighborhood_results:
        click.echo("Error: JSON results file has no neighbourhood metrics.", err=True)
        sys.exit(_EXIT_INVALID)

    k_values = sorted(report_data.neighborhood_results)
    k_region = 10 if 10 in report_data.neighborhood_results else k_values[0]
    nm = report_data.neighborhood_results[k_region]

    if len(nm.jaccard_per_point) == 0:
        click.echo(
            "Error: JSON results file does not contain per-point arrays. "
            "Re-run `edm compare` with --include-per-point to enable region analysis.",
            err=True,
        )
        sys.exit(_EXIT_INVALID)

    n_items = len(nm.jaccard_per_point)

    try:
        raw_labels = load_labels(labels_path, expected_n=n_items)
    except (FileNotFoundError, ValueError) as exc:
        click.echo(f"Error: {exc}", err=True)
        sys.exit(_EXIT_INVALID)

    label_data = build_label_data(raw_labels)
    thresholds = load_thresholds(None)

    region_analysis = compute_drift_regions(
        label_data.labels, nm, thresholds, primary_k=k_region
    )
    recommendation = generate_recommendation(
        report_data.overall_severity or Severity.LOW,
        report_data.metric_severities,
        region_analysis,
    )

    updated = ReportData(
        embeddings_a_path=report_data.embeddings_a_path,
        embeddings_b_path=report_data.embeddings_b_path,
        n_items=report_data.n_items,
        dim_a=report_data.dim_a,
        dim_b=report_data.dim_b,
        warnings=report_data.warnings,
        neighborhood_results=report_data.neighborhood_results,
        distance_metrics=report_data.distance_metrics,
        geometry_metrics=report_data.geometry_metrics,
        cluster_metrics=report_data.cluster_metrics,
        hubness_metrics=report_data.hubness_metrics,
        region_analysis=region_analysis,
        recommendation=recommendation,
        label_data=label_data,
        overall_severity=report_data.overall_severity,
        metric_severities=report_data.metric_severities,
        include_per_point=False,
    )

    if output_format == "json":
        text = format_json_report(updated)
    elif output_format == "markdown":
        text = format_markdown_report(updated)
    else:
        text = format_text_report(updated)

    _write_output(text, output, quiet=False)


if __name__ == "__main__":
    main()
