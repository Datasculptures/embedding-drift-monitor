# Embedding Drift Monitor — Project History

A complete record of every phase of the EDM build, from blank directory to v1.0.0.

---

## Overview

EDM is a Python CLI tool that quantifies how much an embedding space changes when the underlying model is updated, swapped, or retrained. Given the same corpus embedded under two models (or model versions), it runs a six-metric battery and produces a report identifying where the space shifted and how severely.

It is the third tool in the datasculptures embedding space trilogy:
- **LLE** — What structures exist in this embedding space? (Exploration)
- **RQB** — When I reduce this space, how much structure is preserved? (Evaluation)
- **EDM** — When the underlying model changes, how much structure shifts? (Monitoring)

**Total development time:** Six sessions across two calendar days (2026-04-27 and 2026-05-05).

---

## Phase 0 — Scaffolding (v0.1.0)

**Branch:** `feature/phase-0-scaffold`
**Session:** 1 (2026-04-27)
**Tag:** v0.1.0

### Goal
Establish the project foundation: repository structure, tooling configuration, and a passing CI baseline — with no real implementation yet.

### What was built

**Repository and tooling**
- Git repository initialised with conventional commits discipline from the first commit
- `pyproject.toml` configured for PEP 621 with full `ruff`, `mypy`, `pytest`, and `coverage` settings
- `CLAUDE.md` project file documenting all non-negotiable constraints (security, code quality, git workflow, architecture invariants) for the lifetime of the project
- `LICENSE` (MIT 2026), `.gitignore`, stub `README.md`

**Package skeleton**
- `src/edm/` layout (consistent with the datasculptures portfolio pattern)
- `src/edm/__init__.py` (`__version__ = "0.1.0"`), `__main__.py`, and a CLI skeleton in `cli.py` wired up to Click with `--version` and `--help`
- 20 stub modules across all subpackages (`io/`, `core/`, `metrics/`, `analysis/`, `config/`), each with a Google-style module docstring but no implementation

**Tests**
- `tests/conftest.py` and `tests/test_smoke.py` with 4 smoke tests: version string correct, `--version` exits 0, `--help` exits 0, `compare --help` exits 0

### Key decisions made
- `src/` layout chosen over a flat `edm/` root for consistency with portfolio
- `mypy --strict` as the permanent type checking target
- Line length 100, Python 3.11 target for ruff/mypy (runtime: Python 3.12, which works fine)
- 50 MB file size cap for embedding matrices (vs. the portfolio-standard 10 MB) — documented rationale: a 10K × 768d float32 matrix is ~30 MB

### Metrics at completion
- Tests: 4 passing
- Coverage: 100% (only real code was `cli.py` + `__init__.py`)
- Ruff: 0 errors | Mypy: 0 errors

---

## Phase 1 — Neighbourhood Metrics (v0.2.0)

**Branch:** `feature/phase-1-neighborhood`
**Session:** 2 (2026-05-05)
**Tag:** v0.2.0

### Goal
Implement the first two metrics of the battery (Jaccard neighbourhood stability and Spearman rank correlation), the full I/O stack needed to load embeddings, and a working `edm compare` command that produces a text report.

### What was built

**`edm/io/loaders.py`**
- Loads `.npy`, `.npz`, `.csv`, and `.tsv` embedding files into NumPy arrays
- File size guard: 50 MB cap for `.npy`/`.npz`, 10 MB cap for `.csv`/`.tsv`, checked with `path.stat().st_size` before any open call
- `numpy.load(..., allow_pickle=False)` on all binary loads — no exceptions
- Error messages use `path.name` only, never the full resolved path

**`edm/core/validation.py`**
- `ValidationReport` dataclass with typed warning and error lists
- `ShapeMismatchError` (exit code 10): raised when row counts differ between matrices A and B
- `DegenerateInputError` (exit code 11): raised for all-NaN, zero-variance, or fewer-than-2-row inputs

**`edm/core/knn.py`**
- `compute_knn(embeddings, k)`: builds a k-NN index using scikit-learn's `NearestNeighbors`, returns index and distance arrays
- `compute_knn_multi_k(embeddings, k_values)`: computes once at max-k then slices — avoids redundant index builds for multiple k values

**`edm/metrics/neighborhood.py`**
- `NeighborhoodMetrics` frozen dataclass (per-k Jaccard mean/std, Spearman mean/std, NaN handling)
- `_jaccard_per_point`: per-row Jaccard intersection over union between A and B neighbour sets
- `compute_neighborhood_stability`: orchestrates multi-k Jaccard and Spearman computation

**`edm/io/exporters.py`**
- `format_text_report`: human-readable text output with severity bands and an interpretation paragraph

**`edm/cli.py`**
- `edm compare EMBEDDINGS_A EMBEDDINGS_B`: multi-k, `--output`, `--quiet`
- `edm quick EMBEDDINGS_A EMBEDDINGS_B`: Jaccard at k=10 only, one-line output
- Exit code mapping: 0 success, 2 bad args, 3 path/size violation, 10 shape mismatch, 11 degenerate

**Tests**
- `tests/conftest.py`: shared fixtures — `small_embeddings` (20 × 10 float32), `perturbed` (small rotation), `scrambled` (row-shuffled)
- 6 test files: `test_loaders`, `test_validation`, `test_knn`, `test_neighborhood`, `test_exporters`, `test_cli_compare`

### Key decisions made
- Max-k-then-slice strategy for multi-k k-NN: build the index once at the largest k, then slice for smaller k values
- `errors='strict'` on all text file opens — invalid UTF-8 raises immediately rather than being silently replaced
- Jaccard denominator: `|A ∪ B| = 2k - |A ∩ B|` (valid because both sets have exactly k elements)

### Metrics at completion
- Tests: 100 passing
- Coverage: 97% total; all Phase 1 modules ≥ 90%
- Ruff: 0 errors | Mypy: 0 errors

---

## Phase 2 — Distribution Metrics and Severity (v0.3.0)

**Branch:** `feature/phase-2-distribution`
**Session:** 3 (2026-05-05)
**Tag:** v0.3.0

### Goal
Add two more metrics (KS distance distribution shift and Mantel global geometry), introduce the severity classification system, add JSON output, and wire up configurable thresholds.

### What was built

**`edm/core/sampling.py`**
- `SamplingResult` dataclass holding sampled index pairs and the RNG seed used
- `sample_indices(n, sample_size, seed)`: deterministically samples upper-triangle pairs using the `_flat_to_triu` quadratic formula to convert flat indices back to (i, j) pairs — avoids materialising the full O(n²) pair list
- `estimate_pairwise_memory(n)`: estimates RAM required for a full pairwise distance matrix

**`edm/metrics/distance.py`**
- `DistanceDistributionMetrics`: KS statistic and p-value between sampled pairwise distances from A and B (using `scipy.stats.ks_2samp`)
- `GlobalGeometryMetrics`: Spearman correlation between corresponding pairwise distance vectors from A and B (Mantel test)
- Both metrics share the same sampled index pairs for consistency

**`edm/analysis/severity.py`**
- `Severity(StrEnum)`: LOW, MODERATE, HIGH, CRITICAL
- `SeverityThreshold`: configurable per-metric threshold with `higher_is_better` flag
- `classify_severity(value, threshold)`: maps a metric value to a severity level
- `aggregate_severity(severities)`: worst-of-N across all metric severities
- `DEFAULT_THRESHOLDS`: calibrated defaults for all six metrics

**`edm/config/thresholds.py`**
- `load_thresholds(config_path)`: reads a TOML file using `tomllib` and merges overrides onto `DEFAULT_THRESHOLDS`
- Config paths skip the path traversal guard (documented with an explicit comment — operator-supplied paths are trusted)

**`edm/core/progress.py`**
- `ProgressReporter` context manager: writes stage labels to stderr, suppressed when `--quiet` is set

**`edm/io/exporters.py` — updated**
- `ReportData` frozen dataclass: the single structured result object passed from CLI to all formatters
- `format_text_report(ReportData)`: rewritten to consume `ReportData`
- `format_json_report(ReportData)`: JSON output with NaN-to-null serialisation (JSON spec forbids NaN literals)

**`edm/cli.py` — updated**
- New options on `compare`: `--format`, `--sample-size`, `--seed`, `--include-per-point`, `--config`, `--no-distance`, `--no-geometry`

**Tests**
- 7 new test files: `test_sampling`, `test_distance_metrics`, `test_severity`, `test_thresholds`, `test_progress`, updated `test_exporters`, updated `test_cli_compare_phase2`

### Key decisions made
- `_flat_to_triu` quadratic formula for index sampling: avoids `O(n²)` memory by converting flat indices to upper-triangle `(i, j)` pairs without enumerating all pairs first
- NaN serialised as JSON `null`, not the string `"NaN"` — preserves parsability by downstream tools
- All computations are deterministic given the same seed — every output format has a byte-equality repeat-run test

### Metrics at completion
- Tests: 210 passing (110 new in Phase 2)
- Coverage: 99% total; all Phase 2 modules at 100%
- Ruff: 0 errors | Mypy: 0 errors

---

## Phase 3 — Cluster Stability and Hubness (v0.4.0)

**Branch:** `feature/phase-3-cluster-hubness`
**Session:** 4 (2026-05-05)
**Tag:** v0.4.0

### Goal
Add the final two metrics of the six-metric battery: HDBSCAN cluster membership stability (ARI) and hubness N_k shift (Spearman).

### What was built

**`edm/metrics/cluster.py`**
- `ClusterInfo`: cluster label arrays and noise counts for one embedding space
- `ClusterStabilityMetrics`: overall ARI, per-cluster ARI breakdown, noise fraction, and cluster counts
- `discover_clusters(embeddings, min_cluster_size)`: wraps HDBSCAN to produce `ClusterInfo`
- `compute_cluster_stability(a, b, min_cluster_size)`: runs HDBSCAN on both spaces, computes overall ARI via `sklearn.metrics.adjusted_rand_score`, and per-cluster stability via `_per_cluster_stability`
- `_per_cluster_stability`: for each cluster label in A, finds the most-overlapping cluster in B and computes their pairwise ARI

**`edm/metrics/hubness.py`**
- `HubnessMetrics`: Spearman correlation and p-value of N_k distributions, hub skewness for both spaces
- `_compute_nk(knn_indices)`: counts how many times each point appears as a neighbour across the corpus — produces the N_k (hubness) vector
- `compute_hubness_shift(a, b, k)`: computes N_k for both spaces and measures their Spearman correlation; NaN guard when all N_k values are identical (zero-variance correlation undefined)

**`edm/analysis/severity.py` — updated**
- `cluster_ari` and `hubness_correlation` severity thresholds added to `DEFAULT_THRESHOLDS`

**`edm/io/exporters.py` — updated**
- `ReportData` gains `cluster_metrics` and `hubness_metrics` fields
- Cluster stability and hubness shift sections added to text and JSON output
- JSON schema version bumped to `3.0`

**`edm/cli.py` — updated**
- New options on `compare`: `--no-clusters`, `--no-hubs`, `--min-cluster-size`
- NaN guard on hubness severity: when Spearman correlation is NaN, severity defaults to CRITICAL with a warning

**Tests**
- `test_cluster.py`: 20 tests — identical embeddings (ARI=1.0), scrambled (ARI≈0), noise fraction, per-cluster stability, min-cluster-size effects, skip flag
- `test_hubness.py`: 15 tests — known hub distributions, Spearman correlation validation, NaN guard, skip flag
- `test_cli_compare_phase3.py`: 17 tests — all three new CLI flags, JSON output with cluster and hubness sections

### Key decisions made
- Per-cluster stability computed as pairwise ARI between each source cluster and its best-matching target cluster, not just a global label mapping — this gives meaningful per-region diagnostics even when cluster counts differ
- Hub skewness reported alongside the Spearman correlation as an additional signal of pathological hub concentration (hubness problem)

### Metrics at completion
- Tests: 262 passing (52 new in Phase 3)
- Coverage: 99% total; `cluster.py` and `hubness.py` at 100%
- Ruff: 0 errors | Mypy: 0 errors

---

## Phase 4 — Regions, Recommendations, and Markdown (v0.5.0)

**Branch:** `feature/phase-4-regions`
**Session:** 5 (2026-05-05)
**Tag:** v0.5.0

### Goal
Enable corpus-level drift to be broken down by semantic region. Add label and metadata ingestion, per-region analysis, a recommendation engine, markdown output, and two new subcommands.

### What was built

**`edm/io/labels.py`**
- `LabelData`: dataclass holding the label array, unique label list, and optional metadata columns
- `load_labels(path, expected_n)`: reads a plain-text file (one label per line, UTF-8, 10 MB cap); validates count against `expected_n`; strips leading/trailing whitespace; accepts both LF and CRLF line endings
- `load_metadata(path)`: dispatches to CSV or JSON reader; numeric columns stored as `float64`, non-numeric as string arrays
- `build_label_data(labels, metadata)`: combines both into `LabelData`

**`edm/analysis/drift_regions.py`**
- `RegionMetrics`: per-label mean Jaccard, mean Spearman, item count, and overall region severity
- `DriftRegionAnalysis`: sorted list of `RegionMetrics` plus worst-region identifier
- `compute_drift_regions(report_data, label_data)`: groups per-point Jaccard and Spearman arrays by label, computes means, classifies each region's severity using the same threshold system as the global metrics

**`edm/analysis/recommendations.py`**
- `Recommendation`: action string, summary sentence, detail paragraphs, and affected region list
- `generate_recommendation(overall_severity, region_analysis)`: maps severity to an opinionated action (LOW → safe to deploy; MODERATE → review; HIGH → full review; CRITICAL → do not deploy), appends region-specific context when drift is concentrated in particular areas

**`edm/io/exporters.py` — updated**
- `format_markdown_report(ReportData)`: structured markdown with a metadata table, one section per metric, a sortable drift regions table, recommendation, and methodology note
- `_escape_markdown`: escapes `_`, `.`, `-`, `|`, `*`, `` ` `` in label strings to prevent table corruption
- Region and recommendation sections added to text and JSON output
- `regions` and `recommendation` top-level keys in JSON; JSON schema version bumped to `4.0`
- `ReportData` gains `region_analysis`, `recommendation`, and `label_data` fields

**`edm/cli.py` — updated**
- `compare` gains: `-l/--labels`, `-m/--metadata`, `--format markdown`
- `edm report JSON_RESULTS`: converts a saved JSON file to text or markdown; supports `--format`, `--output`
- `edm identify-regions JSON_RESULTS -l LABELS_FILE`: applies a labels file to per-point arrays from a saved JSON (requires `--include-per-point` at compare time); supports `--format`, `--output`
- `_write_output(content, output_path, force)`: shared helper for writing to file or stdout
- `_json_to_report_data(path)`: deserialises a saved JSON results file back into a `ReportData` for the report and identify-regions subcommands

**Tests**
- `test_labels.py`, `test_drift_regions.py`, `test_recommendations.py`, `test_markdown_exporter.py`, `test_cli_report.py`, `test_cli_identify_regions.py`, `test_cli_compare_phase4.py` — 111 new tests

### Key decisions made
- `_escape_markdown` required because region labels (user-supplied strings) can contain `_`, `.`, and `-`, which are all meaningful markdown characters that break table rendering
- `identify-regions` requires `--include-per-point` at compare time because per-point arrays are the only way to do region breakdown from a saved JSON without re-running the full analysis
- Recommendation engine is opinionated by design — severity levels map directly to go/no-go deployment actions

### Metrics at completion
- Tests: 373 passing (111 new in Phase 4)
- Coverage: 98% total; all Phase 4 modules ≥ 93%
- Ruff: 0 errors | Mypy: 0 errors

---

## Phase 5 — Polish and Release (v1.0.0)

**Branch:** `feature/phase-5-release`
**Session:** 6 (2026-05-05)
**Tag:** v1.0.0

### Goal
Harden edge cases, add the `--force` and `--exclude-nan` flags, optimise performance, polish documentation, and produce verified PyPI packaging artifacts.

### What was built

**`--force` flag**
- Added to `compare`, `report`, and `identify-regions`
- Bypasses the output file overwrite guard — without it, writing to an existing file exits with an error message directing the user to remove the file or use `--force`

**`--exclude-nan` flag**
- Added to `compare`
- Computes the union of NaN/Inf row indices across both matrices (using `np.isfinite`)
- Removes the same rows from both A and B before analysis — ensures both matrices remain aligned
- When `--labels` is also used, loads the labels file against the original row count then applies the same mask, so labels stay aligned with the trimmed matrices
- Logs excluded indices to stderr (first 10 shown, with a count if more)

**HDBSCAN memory warning**
- Before running cluster analysis, estimates RAM: `n_items * n_items * 8 / 1e9` GB
- If the estimate exceeds 4 GB, a warning is printed to stderr pointing the user to `--no-clusters`

**Jaccard pre-sort optimisation**
- `_jaccard_per_point` pre-sorts both k-NN index matrices with a single `np.sort(..., axis=1)` call (vectorised, executed in NumPy C code) before entering the Python loop
- `np.intersect1d(..., assume_unique=True)` then uses the faster sorted-merge code path instead of a set operation

**`_truncate_label` helper**
- Labels longer than 100 characters are truncated to 97 characters + `"..."` in all output formats — prevents layout-breaking in tables

**Markdown region table cap**
- The drift regions table in markdown output is limited to 20 rows
- When more regions exist, a note is appended: `> Showing 20 of N regions. Use edm identify-regions for the full breakdown.`

**Test hardening**
- `test_edge_cases.py` (26 tests): single-row matrix, single-column matrix, all-zero matrices, different-scale matrices, k=1, k=n-1, duplicate rows, CRLF line endings, whitespace-only labels (rejected), leading/trailing whitespace stripped, long-label truncation, `--exclude-nan` basic and with labels, `--exclude-nan` reducing corpus below k, `--force` for compare and report, HDBSCAN 4 GB threshold boundary check, markdown region table cap
- `test_performance.py` (3 tests): 1K × 768d corpus completes in < 10 s (default suite); 10K and 100K tests gated behind `@pytest.mark.slow` and excluded from the default run

**Documentation**
- `README.md`: complete rewrite — installation, quickstart, full CLI reference for all four subcommands, input formats (embeddings, labels, metadata), six-metric battery table, severity level table, TOML configuration guide, output format descriptions (text, JSON, markdown), performance benchmarks table, portfolio context, license
- `CHANGELOG.md`: retroactive from v0.1.0 through v1.0.0, following Conventional Commits conventions
- `SECURITY_AUDIT.md`: eight pre-release security checks, all passing — no pickle, no subprocess, no network, `allow_pickle=False` on all numpy.load calls, no full resolved paths in error messages (config path exception documented), file size checks before every open, explicit UTF-8 encoding on all text opens, no secrets or credentials

**PyPI packaging**
- `pyproject.toml` updated: version `1.0.0`, `readme = "README.md"`, `Development Status :: 5 - Production/Stable` classifier, `[project.urls]` with Homepage/Repository/Issues, `build >= 1.0` and `twine >= 4.0` added to dev dependencies, `@pytest.mark.slow` marker registered
- `python -m build`: produces `embedding_drift_monitor-1.0.0.tar.gz` and `embedding_drift_monitor-1.0.0-py3-none-any.whl`
- `twine check dist/*`: both artifacts PASS

**Known non-blocking issue**
- `pyproject.toml` uses the deprecated `[project.license]` TOML table format — setuptools warns but the build succeeds; the deadline to fix is 2027-02-18

### Metrics at completion
- Tests: 399 passing (non-slow), 2 deselected slow
- Coverage: 98%
- Ruff: 0 errors | Mypy: 0 errors

---

## Final State

| Phase | Version | Key deliverable | Tests | Coverage |
|-------|---------|-----------------|-------|----------|
| 0 — Scaffolding | 0.1.0 | Repo structure, tooling, stubs, smoke tests | 4 | 100% |
| 1 — Neighbourhood | 0.2.0 | Loaders, validation, k-NN, Jaccard, Spearman, text report | 100 | 97% |
| 2 — Distribution | 0.3.0 | KS shift, Mantel geometry, severity system, JSON output, TOML config | 210 | 99% |
| 3 — Cluster + Hubness | 0.4.0 | HDBSCAN ARI, hubness N_k Spearman, skip flags | 262 | 99% |
| 4 — Regions + Reporting | 0.5.0 | Labels, per-region analysis, recommendations, markdown, report/identify-regions | 373 | 98% |
| 5 — Polish + Release | 1.0.0 | --force, --exclude-nan, edge cases, performance, docs, PyPI artifacts | 399 | 98% |

**Six metrics implemented:**

| # | Metric | Module |
|---|--------|--------|
| 1 | Neighbourhood stability (Jaccard) | `metrics/neighborhood.py` |
| 2 | Neighbourhood rank correlation (Spearman) | `metrics/neighborhood.py` |
| 3 | Distance distribution shift (KS test) | `metrics/distance.py` |
| 4 | Global geometry (Mantel correlation) | `metrics/distance.py` |
| 5 | Cluster membership stability (HDBSCAN + ARI) | `metrics/cluster.py` |
| 6 | Hubness shift (N_k Spearman) | `metrics/hubness.py` |

**Next step:** `twine upload dist/*` to publish to PyPI.
