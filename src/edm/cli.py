"""Command-line interface for EDM — orchestration only."""

import sys
from pathlib import Path

import click

from edm import __version__
from edm.analysis.severity import aggregate_severity, classify_severity
from edm.config.thresholds import load_thresholds
from edm.core.knn import compute_knn, compute_knn_multi_k
from edm.core.sampling import sample_indices
from edm.core.validation import DegenerateInputError, ShapeMismatchError, validate_embedding_pair
from edm.io.exporters import ReportData, _jaccard_band, format_json_report, format_text_report
from edm.io.loaders import load_embeddings
from edm.metrics.cluster import compute_cluster_stability
from edm.metrics.distance import compute_distance_distribution_shift, compute_global_geometry
from edm.metrics.hubness import compute_hubness_shift
from edm.metrics.neighborhood import compute_neighborhood_metrics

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
    help="Comma-separated k values for neighbourhood metrics.",
)
@click.option(
    "-o",
    "--output",
    "output_path",
    type=click.Path(dir_okay=False),
    default=None,
    help="Output file path. Defaults to stdout.",
)
@click.option(
    "-q",
    "--quiet",
    is_flag=True,
    help="Suppress progress output to stderr.",
)
@click.option(
    "--format",
    "output_format",
    type=click.Choice(["text", "json"]),
    default="text",
    show_default=True,
    help="Output format.",
)
@click.option(
    "--sample-size",
    default=5000,
    show_default=True,
    help="Maximum number of pairs for distance metrics.",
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
    help="Include per-point arrays in JSON output.",
)
@click.option(
    "--config",
    "config_path",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help="Path to a TOML config file with custom severity thresholds.",
)
@click.option(
    "--no-distance",
    is_flag=True,
    help="Skip the KS distance distribution metric.",
)
@click.option(
    "--no-geometry",
    is_flag=True,
    help="Skip the Mantel global geometry metric.",
)
@click.option(
    "--no-clusters",
    is_flag=True,
    help="Skip the HDBSCAN cluster stability metric.",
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
) -> None:
    """Compare two embedding matrices and report drift metrics."""
    try:
        k_values = _parse_k_values(k_values_str)
    except click.BadParameter as exc:
        click.echo(f"Error: {exc}", err=True)
        sys.exit(_EXIT_INVALID)

    # Validate output path before doing any work
    if output_path is not None:
        out = Path(output_path)
        if out.exists():
            click.echo(
                f"Error: Output file '{out.name}' already exists. Remove it first.",
                err=True,
            )
            sys.exit(_EXIT_INVALID)

    # Load thresholds (operator-supplied config, exempt from traversal guard)
    thresholds = load_thresholds(Path(config_path) if config_path is not None else None)

    try:
        _emit("Loading embeddings...", quiet)
        a_arr = load_embeddings(embeddings_a)
        b_arr = load_embeddings(embeddings_b)

        _emit("Validating...", quiet)
        report = validate_embedding_pair(a_arr, b_arr)

        n_items = report.n_items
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
            _emit("Computing cluster stability (HDBSCAN)...", quiet)
            cluster_metrics = compute_cluster_stability(
                a_arr, b_arr, min_cluster_size=min_cluster_size
            )

        hubness_metrics = None
        if not no_hubs:
            _emit("Computing hubness shift...", quiet)
            k_hub = sorted(knn_a)[-1]
            hubness_metrics = compute_hubness_shift(knn_a[k_hub], knn_b[k_hub])

        # Classify severities
        metric_severities: dict[str, object] = {}
        # Use the largest k for neighbourhood severity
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

        from edm.analysis.severity import Severity

        typed_severities: dict[str, Severity] = {
            k: v for k, v in metric_severities.items() if isinstance(v, Severity)
        }
        overall = aggregate_severity(list(typed_severities.values()))

        _emit("Generating report...", quiet)
        report_data = ReportData(
            embeddings_a_path=Path(embeddings_a).name,
            embeddings_b_path=Path(embeddings_b).name,
            n_items=report.n_items,
            dim_a=report.dim_a,
            dim_b=report.dim_b,
            warnings=report.warnings,
            neighborhood_results=neighborhood_results,
            distance_metrics=distance_metrics,
            geometry_metrics=geometry_metrics,
            cluster_metrics=cluster_metrics,
            hubness_metrics=hubness_metrics,
            overall_severity=overall,
            metric_severities=typed_severities,
            include_per_point=include_per_point,
        )

        if output_format == "json":
            text = format_json_report(report_data)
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

    if output_path is not None:
        Path(output_path).write_text(text, encoding="utf-8")
        _emit(f"Report written to {Path(output_path).name}.", quiet)
    else:
        click.echo(text)


@main.command()
@click.argument("embeddings_a", type=click.Path(exists=True, dir_okay=False))
@click.argument("embeddings_b", type=click.Path(exists=True, dir_okay=False))
def quick(embeddings_a: str, embeddings_b: str) -> None:
    """Fast drift check: neighbourhood stability at k=10 only."""
    try:
        a_arr = load_embeddings(embeddings_a)
        b_arr = load_embeddings(embeddings_b)
        report = validate_embedding_pair(a_arr, b_arr)

        if report.n_items <= 10:
            click.echo(
                f"Error: n_items={report.n_items} is too small for k=10.",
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


if __name__ == "__main__":
    main()
