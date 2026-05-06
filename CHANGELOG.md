# Changelog

All notable changes to this project will be documented in this file.
This project follows [Conventional Commits](https://www.conventionalcommits.org/).

## [1.0.0] — 2026-05-05

### Added
- `--force` flag on `compare`, `report`, and `identify-regions` to overwrite existing output files
- `--exclude-nan` flag on `compare` to drop rows containing NaN or Inf from both matrices before analysis; excluded rows are also removed from the labels array when `--labels` is used
- HDBSCAN memory warning when the corpus is large enough that cluster analysis may require > 4 GB RAM
- `_truncate_label` helper — labels longer than 100 characters are truncated with `...` in all output formats
- Markdown region table capped at 20 rows; a note is appended when the full list is larger
- Jaccard computation pre-sorts both index arrays once as a vectorised numpy call, reducing Python-level sort overhead for large corpora
- `@pytest.mark.slow` marker for performance tests; excluded from the default test run
- Performance regression test: 1K corpus completes within 10 seconds
- Comprehensive edge case test suite (`test_edge_cases.py`): boundary conditions, NaN exclusion, `--force`, Windows line endings, label whitespace, long labels, all-zero matrices, k=1, k=n-1, duplicate rows
- Complete README with installation, quickstart, full CLI reference, metric explanations, severity interpretation, configuration, and output format documentation
- `CHANGELOG.md`
- `SECURITY_AUDIT.md`
- `build` and `twine` added to dev dependencies
- Project URLs in `pyproject.toml` (Homepage, Repository, Issues)
- `readme = "README.md"` in `pyproject.toml`
- `Development Status :: 5 - Production/Stable` classifier

### Changed
- `--help` text polished for all options across all subcommands
- JSON schema version remains `4.0` (no schema changes in Phase 5)
- Version bumped from `0.5.0` to `1.0.0`

## [0.5.0] — 2026-05-05

### Added
- Labels file ingestion (`edm/io/labels.py`): `LabelData`, `load_labels`, `load_metadata` (CSV + JSON), `build_label_data`
- Per-region drift analysis (`edm/analysis/drift_regions.py`): `RegionMetrics`, `DriftRegionAnalysis`, `compute_drift_regions`
- Recommendations engine (`edm/analysis/recommendations.py`): `Recommendation`, `generate_recommendation` with severity-to-action mapping and contextual details
- Markdown output format (`format_markdown_report`): metadata table, all metric sections, drift regions table, recommendation, methodology
- `_escape_markdown` helper for safe table cells
- Region and recommendation sections in text and JSON output
- `regions` and `recommendation` top-level keys in JSON output; JSON version bumped to `4.0`
- `ReportData` gains `region_analysis`, `recommendation`, and `label_data` fields
- `-l/--labels` and `-m/--metadata` options on `compare`
- `--format markdown` option on `compare`
- `edm report` subcommand: converts saved JSON to text or markdown
- `edm identify-regions` subcommand: applies labels to per-point arrays from saved JSON

## [0.4.0] — 2026-05-05

### Added
- Cluster membership stability (`edm/metrics/cluster.py`): `ClusterInfo`, `ClusterStabilityMetrics`, `discover_clusters`, `compute_cluster_stability`, `_per_cluster_stability`
- Hubness shift analysis (`edm/metrics/hubness.py`): `HubnessMetrics`, `_compute_nk`, `compute_hubness_shift` using Spearman correlation of N_k distributions
- `cluster_ari` and `hubness_correlation` thresholds in `DEFAULT_THRESHOLDS`
- Cluster stability and hubness shift sections in text and JSON output; JSON version bumped to `3.0`
- `cluster_metrics` and `hubness_metrics` fields in `ReportData`
- `--no-clusters`, `--no-hubs`, and `--min-cluster-size` options on `compare`
- NaN guard on hubness severity classification

## [0.3.0] — 2026-05-05

### Added
- Distance distribution shift (`edm/metrics/distance.py`): `DistanceDistributionMetrics`, `compute_distance_distribution_shift` (KS test)
- Global geometry (`edm/metrics/distance.py`): `GlobalGeometryMetrics`, `compute_global_geometry` (Mantel correlation)
- Sampling infrastructure (`edm/core/sampling.py`): `SamplingResult`, `sample_indices`, `estimate_pairwise_memory`
- Severity classification (`edm/analysis/severity.py`): `Severity`, `SeverityThreshold`, `classify_severity`, `aggregate_severity`, `DEFAULT_THRESHOLDS`
- Configurable thresholds via TOML (`edm/config/thresholds.py`)
- Progress reporting (`edm/core/progress.py`)
- `ReportData` dataclass; `format_json_report`; JSON output with NaN-to-null serialisation
- `--format`, `--sample-size`, `--seed`, `--include-per-point`, `--config`, `--no-distance`, `--no-geometry` options on `compare`

## [0.2.0] — 2026-05-05

### Added
- Embedding loaders (`edm/io/loaders.py`): `.npy`, `.npz`, `.csv`, `.tsv` with 50 MB / 10 MB caps; `allow_pickle=False`
- Input validation (`edm/core/validation.py`): `ValidationReport`, `ShapeMismatchError`, `DegenerateInputError`
- k-NN infrastructure (`edm/core/knn.py`): `compute_knn`, `compute_knn_multi_k`
- Neighbourhood stability (`edm/metrics/neighborhood.py`): Jaccard + Spearman with NaN handling and std fields
- Text report formatter
- `edm compare` subcommand (multi-k, `--output`, `--quiet`)
- `edm quick` subcommand

## [0.1.0] — 2026-04-27

### Added
- Project scaffolding: `src/edm/` layout, `pyproject.toml`, `CLAUDE.md`, `LICENSE`, `.gitignore`
- CLI skeleton with `--version` and `--help`
- 20 stub modules with docstrings
- Smoke test suite
