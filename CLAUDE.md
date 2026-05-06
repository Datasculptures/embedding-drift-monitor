# Embedding Drift Monitor — Claude Code Project File

> Place this file at the project root as `CLAUDE.md`.
> At the start of every session, tell Claude Code: **"Read CLAUDE.md before doing anything."**
> Update the `## Current state` section after each phase completes.

---

## What this project is

A Python CLI tool that quantifies how much an embedding space changes when
the underlying embedding model is updated, swapped, or retrained. Given a
reference corpus embedded under two models (or model versions), EDM computes
a six-metric battery and produces an opinionated report identifying where
the space shifted and how severely.

Third member of the datasculptures embedding space trilogy:
- **LLE** — What structures exist in this embedding space? (Exploration)
- **RQB** — When I reduce this space, how much structure is preserved? (Evaluation)
- **EDM** — When the underlying model changes, how much structure shifts? (Monitoring)

Part of the datasculptures portfolio — datasculptures.com.

---

## Current state

**Phase:** 5 — complete / v1.0.0 released
**Branch:** main (tagged v1.0.0)
**Next step:** N/A — all phases complete. Ready for PyPI publish (`twine upload dist/*`).

## Session 1 — 2026-04-27
### Branch: feature/phase-0-scaffold
### Completed:
- [x] Directory structure: src/edm/ layout with all subpackages
- [x] CLAUDE.md, LICENSE (MIT 2026), .gitignore
- [x] pyproject.toml (PEP 621, ruff/mypy/pytest/coverage config)
- [x] src/edm/__init__.py (__version__=0.1.0), __main__.py, cli.py
- [x] 20 stub modules with docstrings only
- [x] tests/__init__.py, conftest.py, test_smoke.py (4 smoke tests)
- [x] README.md
- [x] git init, conventional commits, --no-ff merge to main, v0.1.0 tag
- [x] pip install -e .[dev] verified
### Tests added: 4 (all passing)
### Coverage: 100% (all stubs, only real code is cli.py + __init__.py)
### Open issues:
- [ ] Python 3.12 is installed (not 3.11) — runtime works fine; mypy targets 3.11 as required

## Session 2 — 2026-05-05
### Branch: feature/phase-1-neighborhood
### Completed:
- [x] edm/io/loaders.py — .npy/.npz/.csv/.tsv with 50MB/10MB caps, allow_pickle=False
- [x] edm/core/validation.py — ValidationReport, ShapeMismatchError, DegenerateInputError
- [x] edm/core/knn.py — compute_knn + compute_knn_multi_k (max-k-then-slice)
- [x] edm/metrics/neighborhood.py — Jaccard + Spearman with NaN handling, std fields
- [x] edm/io/exporters.py — text report with severity bands and interpretation paragraph
- [x] edm/cli.py — functional compare (multi-k, --output, --quiet) and quick commands
- [x] tests/conftest.py — shared fixtures (small_embeddings, perturbed, scrambled)
- [x] 6 test files: test_loaders, test_validation, test_knn, test_neighborhood, test_exporters, test_cli_compare
- [x] --no-ff merge to main, v0.2.0 tagged
### Tests added: 100 (all passing)
### Coverage: 97% total; all Phase 1 modules ≥ 90%
### Open issues:
- [ ] cli.py lines 159-160, 202-203: TOCTOU FileNotFoundError guards — unreachable via Click (intentional)
### Next session starts at:
- [ ] git checkout -b feature/phase-2-distribution
- [ ] Implement edm/core/sampling.py per Phase 2 §3.1

## Session 3 — 2026-05-05
### Branch: feature/phase-2-distribution
### Completed:
- [x] edm/core/sampling.py — SamplingResult, sample_indices() (_flat_to_triu quadratic formula), estimate_pairwise_memory()
- [x] edm/metrics/distance.py — DistanceDistributionMetrics, GlobalGeometryMetrics, KS + Spearman Mantel (shared sampling)
- [x] edm/analysis/severity.py — Severity(StrEnum), SeverityThreshold, classify_severity(), aggregate_severity(), DEFAULT_THRESHOLDS
- [x] edm/config/thresholds.py — load_thresholds() with tomllib TOML override support
- [x] edm/core/progress.py — ProgressReporter context manager (sys.stderr, quiet suppression)
- [x] edm/io/exporters.py — ReportData dataclass, updated format_text_report(ReportData), format_json_report(), NaN→null
- [x] edm/cli.py — --format, --sample-size, --seed, --include-per-point, --config, --no-distance, --no-geometry
- [x] fix(types): npt.NDArray[Any] on all ndarray parameters (mypy strict + numpy 1.26 stubs)
- [x] src/edm/__init__.py __version__ bumped to 0.3.0
- [x] 7 new test files; test_exporters.py updated to ReportData API
- [x] --no-ff merge to main, v0.3.0 tagged
### Tests added: 210 total (110 new in Phase 2; all passing)
### Coverage: 99% total; all Phase 2 modules at 100%
### Open issues:
- [ ] cli.py lines 271-272, 314-315: TOCTOU FileNotFoundError guards — unreachable via Click (intentional)
- [ ] validation.py lines 90, 95: NaN/Inf warnings for matrix B NaN/Inf (covered by B-side tests; marginal)
### Next session starts at:
- [x] git checkout -b feature/phase-3-cluster-hubness — done

## Session 4 — 2026-05-05
### Branch: feature/phase-3-cluster-hubness
### Completed:
- [x] edm/metrics/cluster.py — ClusterInfo, ClusterStabilityMetrics, discover_clusters(), compute_cluster_stability(), _per_cluster_stability()
- [x] edm/metrics/hubness.py — HubnessMetrics, _compute_nk(), compute_hubness_shift() with Spearman + skewness
- [x] edm/analysis/severity.py — cluster_ari and hubness_correlation thresholds added to DEFAULT_THRESHOLDS
- [x] edm/io/exporters.py — cluster_metrics and hubness_metrics fields in ReportData; cluster_stability and hubness_shift sections in text/JSON; JSON version 3.0
- [x] edm/cli.py — --no-clusters, --no-hubs, --min-cluster-size flags; NaN guard on hubness severity
- [x] src/edm/__init__.py __version__ bumped to 0.4.0
- [x] 3 new test files: test_cluster.py (20 tests), test_hubness.py (15 tests), test_cli_compare_phase3.py (17 tests)
- [x] --no-ff merge to main, v0.4.0 tagged
### Tests added: 262 total (52 new in Phase 3; all passing)
### Coverage: 99% total; cluster.py and hubness.py at 100%
### Open issues:
- [ ] cli.py lines 320-321, 363-364: quick command TOCTOU guards — unreachable via Click (intentional)
### Next session starts at:
- [ ] git checkout -b feature/phase-4-regions
- [ ] Implement edm/io/labels.py per Phase 4 spec

## Session 5 — 2026-05-05
### Branch: feature/phase-4-regions
### Completed:
- [x] edm/io/labels.py — LabelData, load_labels(), load_metadata() (CSV + JSON), build_label_data()
- [x] edm/analysis/drift_regions.py — RegionMetrics, DriftRegionAnalysis, compute_drift_regions()
- [x] edm/analysis/recommendations.py — Recommendation, generate_recommendation() with action/summary/details/affected_regions
- [x] edm/io/exporters.py — format_markdown_report(), _escape_markdown(), region + recommendation sections in text/JSON, JSON version 4.0, ReportData gains region_analysis/recommendation/label_data
- [x] edm/cli.py — compare gains -l/--labels, -m/--metadata, --format markdown; new report subcommand; new identify-regions subcommand; _write_output helper; _json_to_report_data deserializer
- [x] src/edm/__init__.py __version__ bumped to 0.5.0
- [x] 7 new test files: test_labels, test_drift_regions, test_recommendations, test_markdown_exporter, test_cli_report, test_cli_identify_regions, test_cli_compare_phase4 (111 new tests)
- [x] --no-ff merge to main, v0.5.0 tagged
### Tests added: 373 total (111 new in Phase 4; all passing)
### Coverage: 98% total; all Phase 4 modules ≥ 93%
### Open issues:
- [ ] cli.py lines 220-234: _json_to_report_data TOCTOU guards — unreachable in normal flow (intentional)
### Next session starts at:
- [ ] git checkout -b feature/phase-5-polish
- [ ] Audit edge cases, performance profiling, docs, PyPI packaging

## Session 6 — 2026-05-05
### Branch: feature/phase-5-release
### Completed:
- [x] tests/test_cli_compare_phase4.py — 27 tests completing Phase 4 coverage
- [x] perf(neighborhood): pre-sort k-NN index arrays with np.sort(axis=1) before loop
- [x] feat(exporters): _truncate_label (100-char cap with "..."), markdown region table capped at 20 rows
- [x] feat(cli): --force on compare/report/identify-regions, --exclude-nan with NaN row exclusion + label alignment
- [x] feat(cli): HDBSCAN memory warning at > 4 GB estimated usage
- [x] feat(cli): --help strings polished verb-first across all subcommands
- [x] test(phase-5): test_edge_cases.py (26 tests) + test_performance.py (1 fast + 2 slow)
- [x] docs: README complete rewrite, CHANGELOG.md, SECURITY_AUDIT.md
- [x] chore: pyproject.toml v1.0.0, readme, Production/Stable classifier, project URLs, build/twine dev deps, slow marker
- [x] --no-ff merge to main, v1.0.0 tag
- [x] python -m build + twine check: both artifacts PASS
### Tests added: 399 total passing (non-slow), 2 deselected slow
### Coverage: 98%
### Open issues:
- [ ] pyproject.toml license table format deprecated by setuptools (not blocking; deadline 2027-02-18)
### Next session starts at:
- [ ] twine upload dist/* when ready to publish to PyPI

---

## Non-negotiable constraints

These apply to every file, every session, every phase. Do not ask whether
they apply. They always apply.

### Security (enforce without being asked)

- **Path traversal**: all input paths must be resolved with `Path.resolve()`
  and validated with `.relative_to(allowed_root)` before any I/O. The only
  exception is operator-supplied config paths (e.g. `--config`), which skip
  the traversal guard with an explicit code comment explaining why.
- **File size cap**: check `path.stat().st_size` before `open()`. Default
  cap is **50 MB** per embedding file (exemption from the portfolio-standard
  10 MB — documented rationale: a 50K × 768d float32 matrix is ~150 MB;
  a 10K × 300d matrix is ~12 MB; 50 MB accommodates most practical corpora
  while preventing accidental multi-GB loads). Config files and label files
  retain the standard 10 MB cap.
- **Encoding**: always `open(..., encoding='utf-8', errors='strict')` for
  text files (CSV, TSV, labels, config). Binary files (.npy, .npz) use
  `numpy.load(path, allow_pickle=False)`.
- **No pickle**: `allow_pickle=False` on every `numpy.load` call. Do not
  import pickle anywhere in the codebase. Do not use `joblib.load`.
- **No subprocess**: never call `subprocess`, `os.system`, or `os.popen`.
- **No network**: no HTTP requests, no telemetry, no model downloads, no
  API calls. EDM is fully offline.
- **Error messages**: never expose full resolved paths. Use `path.name` only.
  Never echo arbitrary content from input files into error messages.
- **No secrets**: the repository must be safe to publish publicly at any
  commit.

### Code quality (enforce without being asked)

- **Type hints**: every function signature is fully annotated. `mypy --strict`
  must pass with zero errors.
- **Linting**: `ruff check src/ tests/` must report zero errors.
  Line length 100. Target Python 3.11.
- **Tests**: `pytest -v` must pass with zero failures before any commit.
  Coverage target ≥ 90% per module from Phase 1 onward.
- **Determinism**: all computations are deterministic given the same inputs
  and random seed. Every output format has a repeat-run byte-equality test
  where applicable. Sets are sorted before iteration. Floating-point
  accumulation order is fixed.
- **No mutable default arguments.** Use `None` and assign inside the function.
- **Docstrings**: every public function, class, and module has a docstring
  following Google style.

### Git workflow (enforce without being asked)

- **Conventional Commits**: every commit message follows the format
  `type(scope): short description`. Types: `feat`, `fix`, `test`, `docs`,
  `refactor`, `chore`. The diff shows *what*; the message explains *why*.
- **Feature branches**: one branch per phase, named `feature/phase-N-name`.
  Branch from `main`, merge back to `main`.
- **`--no-ff` merges**: always use `git merge --no-ff` to preserve branch
  history in the merge commit.
- **Annotated version tags**: after each phase merge, tag with
  `git tag -a vX.Y.Z -m "Phase N complete: description"`.
- **Small, independently green commits**: each commit should leave the
  project in a state where `pytest` passes and `ruff check` is clean.
  Target 10–30 commits per phase.
- **No squashing on merge.** The commit history is a development journal.

### Architecture invariants

- **Separation of concerns**: io → core → metrics → analysis → cli.
  Metrics modules never import from cli. IO modules never import from
  metrics. The cli module orchestrates; it does not compute.
- **Dataclasses for results**: every metric function returns a frozen
  dataclass, not a dict or tuple. This makes the API self-documenting
  and type-checkable.
- **Pre-computed embeddings only**: EDM does not generate, download, or
  train embeddings. It operates on matrices the user has already produced.
  No embedding model libraries in the dependency tree.

---

## Package layout

```
embedding-drift-monitor/
├── CLAUDE.md
├── LICENSE
├── README.md
├── pyproject.toml
├── .gitignore
├── src/
│   └── edm/
│       ├── __init__.py          # __version__ only
│       ├── __main__.py          # python -m edm
│       ├── cli.py               # Click CLI — orchestration only
│       ├── io/
│       │   ├── __init__.py
│       │   ├── loaders.py       # .npy, .npz, .csv, .tsv → ndarray
│       │   ├── labels.py        # label/metadata loading
│       │   └── exporters.py     # text, json, markdown formatters
│       ├── metrics/
│       │   ├── __init__.py
│       │   ├── neighborhood.py  # Jaccard stability, Spearman rank
│       │   ├── distance.py      # KS shift, Mantel correlation
│       │   ├── cluster.py       # HDBSCAN + ARI
│       │   └── hubness.py       # N_k hub correlation
│       ├── analysis/
│       │   ├── __init__.py
│       │   ├── drift_regions.py # per-region reporting
│       │   ├── severity.py      # threshold classification
│       │   └── recommendations.py
│       ├── core/
│       │   ├── __init__.py
│       │   ├── knn.py           # shared k-NN infrastructure
│       │   ├── sampling.py      # deterministic sampling for pairwise metrics
│       │   ├── validation.py    # input validation and shape checking
│       │   └── progress.py      # stderr progress reporting
│       └── config/
│           ├── __init__.py
│           └── thresholds.py    # default + TOML-overridable severity thresholds
├── tests/
│   ├── __init__.py
│   ├── conftest.py
│   └── ...                      # test files per module
└── docs/
    ├── edm-concept.md           # full concept document
    ├── edm-phase-0.md
    ├── edm-phase-1.md
    └── edm-phase-2.md
```

Note: uses `src/edm/` layout (consistent with TBM and DTS), not a flat
`edm/` at the project root. The `pyproject.toml` must include:

```toml
[tool.setuptools.packages.find]
where = ["src"]
include = ["edm*"]
```

And ruff/mypy/pytest commands reference `src/` not `edm/`:

```
ruff check src/ tests/
mypy src/edm
pytest --cov=edm
```

---

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Success |
| 1 | General / unexpected error |
| 2 | Invalid input (bad arguments, unsupported format, invalid k) |
| 3 | Path or file size violation (traversal attempt, exceeds cap) |
| 10 | Shape mismatch (different row counts between A and B) |
| 11 | Degenerate input (all-NaN matrix, zero-variance space, < 2 rows) |

These are implemented in the CLI layer. Metric modules raise exceptions;
the CLI catches them and maps to exit codes.

---

## Dependencies

**Runtime** (pinned to minimum compatible versions):
- `numpy >= 1.24`
- `scipy >= 1.11`
- `scikit-learn >= 1.3`
- `hdbscan >= 0.8.33`
- `click >= 8.1`

**Dev only:**
- `pytest >= 7.4`
- `pytest-cov >= 4.1`
- `ruff >= 0.1.0`
- `mypy >= 1.5`

No optional dependencies that change output. No network-dependent
libraries. If `hdbscan` requires C++ build tools on Windows, document
the prerequisite but do not remove the dependency.

---

## File size cap rationale

The datasculptures portfolio standard is 10 MB per input file. EDM
requires a higher cap for embedding matrices because the primary input
is a dense numeric array:

| Corpus size | Dimensions | dtype   | File size |
|-------------|-----------|---------|-----------|
| 1,000       | 300       | float32 | ~1.2 MB   |
| 10,000      | 768       | float32 | ~30 MB    |
| 50,000      | 768       | float32 | ~150 MB   |
| 100,000     | 1536      | float32 | ~600 MB   |

EDM sets the embedding file cap at **50 MB** — sufficient for corpora
up to ~16K items at 768 dimensions. Users with larger corpora should
pre-sample before embedding. Text input files (CSV headers, labels,
configs) retain the portfolio-standard 10 MB cap.

The cap is checked via `path.stat().st_size` before any `open()` or
`numpy.load()` call. Violations exit with code 3.

---

## Metric battery (summary)

| # | Metric | Module | Phase |
|---|--------|--------|-------|
| 1 | Neighborhood stability (Jaccard) | neighborhood.py | 1 |
| 2 | Neighborhood rank correlation (Spearman) | neighborhood.py | 1 |
| 3 | Distance distribution shift (KS) | distance.py | 2 |
| 4 | Global geometry (Mantel correlation) | distance.py | 2 |
| 5 | Cluster membership stability (HDBSCAN + ARI) | cluster.py | 3 |
| 6 | Hubness shift (N_k correlation) | hubness.py | 3 |

Severity thresholds are configurable via `.edm.toml`. The overall
severity is the worst individual metric severity.

---

## Phase plan

| Phase | Name | Key deliverables | Version |
|-------|------|-------------------|---------|
| 0 | Scaffolding | Repo structure, pyproject.toml, smoke tests, CI baseline | 0.1.0 |
| 1 | Neighborhood metrics | Loaders, validation, k-NN, Jaccard, Spearman, text output, `compare` + `quick` | 0.2.0 |
| 2 | Distribution + severity | Sampling, KS shift, Mantel, severity module, JSON output, config | 0.3.0 |
| 3 | Cluster + hubs | HDBSCAN, ARI, per-cluster stability, hubness N_k, skip flags | 0.4.0 |
| 4 | Regions + reporting | Labels, metadata, drift regions, markdown output, recommendations | 0.5.0 |
| 5 | Polish + release | Edge cases, performance profiling, docs, PyPI packaging | 1.0.0 |

Detailed requirements for each phase are in `docs/edm-phase-N.md`.

---

## Future considerations (not in any current phase)

- **Sculpture export**: convert the drift map to OBJ/STL geometry
  (consistent with TBM, DTS, ISD sculpture outputs). Design will be
  informed by Phase 4 region analysis.
- **Multi-model comparison**: rank N candidate models pairwise.
  The comparison tool is the correct primitive; wrapper composes it.
- **RQB integration**: use reduction quality as an additional drift signal.
- **Continuous monitoring**: scheduled drift checks. EDM is batch-first;
  monitoring wraps it.

---

## Session startup checklist (every session)

1. Read this file.
2. Check `## Current state` to know where we are.
3. Run `pytest` — confirm the baseline is clean before touching anything.
4. Run `ruff check src/ tests/` — confirm zero warnings.
5. Confirm you are on the correct feature branch (`git branch`).
6. Then proceed with the next step in the active phase.

---

## Session handoff template

After each session, update `## Current state` above and append:

```markdown
## Session N — [date]
### Branch: feature/phase-N-name
### Completed:
- [ ] item
### Tests added:
- [ ] count
### Coverage: XX%
### Open issues:
- [ ] issue
### Next session starts at:
- [ ] task
```

---

*Embedding Drift Monitor — datasculptures.com*
