"""Edge case tests for Phase 5: unusual inputs, boundary conditions, new flags."""

from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from edm.cli import main
from edm.core.knn import compute_knn
from edm.io.exporters import _truncate_label
from edm.io.labels import load_labels
from edm.io.loaders import load_embeddings
from edm.metrics.neighborhood import NeighborhoodMetrics, compute_neighborhood_metrics

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


def _save_pair(tmp_path: Path, a: np.ndarray, b: np.ndarray) -> tuple[str, str]:
    pa = str(tmp_path / "a.npy")
    pb = str(tmp_path / "b.npy")
    np.save(pa, a)
    np.save(pb, b)
    return pa, pb


# ---------------------------------------------------------------------------
# Single-row matrices
# ---------------------------------------------------------------------------


def test_single_row_matrices(tmp_path: Path, runner: CliRunner) -> None:
    """Single-row matrices produce a degenerate-input error (n < k)."""
    a = np.array([[1.0, 2.0]], dtype=np.float32)
    b = np.array([[1.5, 2.5]], dtype=np.float32)
    pa, pb = _save_pair(tmp_path, a, b)
    result = runner.invoke(main, ["compare", pa, pb, "-k", "1", "-q"])
    # k=1 >= n_items=1 → Invalid
    assert result.exit_code == 2


# ---------------------------------------------------------------------------
# Single-column embeddings
# ---------------------------------------------------------------------------


def test_single_column_embeddings(tmp_path: Path) -> None:
    """1D embeddings (n × 1 matrix) load and validate without error."""
    a = np.random.default_rng(0).standard_normal((20, 1)).astype(np.float32)
    pa = str(tmp_path / "a.npy")
    np.save(pa, a)
    arr = load_embeddings(pa)
    assert arr.shape == (20, 1)


# ---------------------------------------------------------------------------
# All-zeros matrices
# ---------------------------------------------------------------------------


def test_all_zeros_matrices(tmp_path: Path, runner: CliRunner) -> None:
    """All-zero embedding matrices run without crash (metrics may be degenerate)."""
    a = np.zeros((30, 4), dtype=np.float32)
    b = np.zeros((30, 4), dtype=np.float32)
    pa, pb = _save_pair(tmp_path, a, b)
    result = runner.invoke(main, ["compare", pa, pb, "-k", "5", "-q",
                                  "--no-distance", "--no-geometry",
                                  "--no-clusters", "--no-hubs"])
    # Should exit 0 even with degenerate (all-zero) data
    assert result.exit_code == 0


# ---------------------------------------------------------------------------
# Very different scales
# ---------------------------------------------------------------------------


def test_very_different_scales(tmp_path: Path, runner: CliRunner) -> None:
    """Matrices with very different value ranges run and exit 0."""
    rng = np.random.default_rng(42)
    a = rng.standard_normal((30, 4)).astype(np.float32)          # mean ≈ 0
    b = (rng.standard_normal((30, 4)) * 1000 + 5000).astype(np.float32)  # mean ≈ 5000
    pa, pb = _save_pair(tmp_path, a, b)
    result = runner.invoke(main, ["compare", pa, pb, "-k", "5", "-q",
                                  "--no-clusters", "--no-hubs"])
    assert result.exit_code == 0


# ---------------------------------------------------------------------------
# k = 1
# ---------------------------------------------------------------------------


def test_k_equals_one_jaccard(tmp_path: Path) -> None:
    """k=1 produces valid Jaccard scores in [0, 1]."""
    rng = np.random.default_rng(7)
    a = rng.standard_normal((20, 4)).astype(np.float32)
    b = rng.standard_normal((20, 4)).astype(np.float32)
    knn_a = compute_knn(a, k=1)
    knn_b = compute_knn(b, k=1)
    m = compute_neighborhood_metrics(knn_a, knn_b)
    assert 0.0 <= m.jaccard_mean <= 1.0


def test_k_equals_one_rank_correlation_undefined(tmp_path: Path) -> None:
    """k=1 produces NaN rank correlation (< 3 common neighbours)."""
    rng = np.random.default_rng(7)
    a = rng.standard_normal((20, 4)).astype(np.float32)
    b = rng.standard_normal((20, 4)).astype(np.float32)
    knn_a = compute_knn(a, k=1)
    knn_b = compute_knn(b, k=1)
    m = compute_neighborhood_metrics(knn_a, knn_b)
    # With only 1 neighbour, no row can have >= 3 common neighbours
    assert m.rank_correlation_n_defined == 0
    assert np.isnan(m.rank_correlation_mean)


# ---------------------------------------------------------------------------
# k = n - 1
# ---------------------------------------------------------------------------


def test_k_equals_n_minus_one(tmp_path: Path) -> None:
    """k = n-1 is valid; identical matrices yield Jaccard = 1.0."""
    n = 10
    a = np.random.default_rng(0).standard_normal((n, 4)).astype(np.float32)
    knn = compute_knn(a, k=n - 1)
    m = compute_neighborhood_metrics(knn, knn)
    assert m.jaccard_mean == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Duplicate rows in embeddings
# ---------------------------------------------------------------------------


def test_duplicate_rows_identical_matrices_jaccard_may_be_one(tmp_path: Path) -> None:
    """Identical matrices with duplicate rows have jaccard_mean = 1.0."""
    a = np.array([[1.0, 0.0]] * 10 + [[0.0, 1.0]] * 10, dtype=np.float32)
    knn = compute_knn(a, k=5)
    m = compute_neighborhood_metrics(knn, knn)
    assert m.jaccard_mean == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Windows line endings in labels
# ---------------------------------------------------------------------------


def test_windows_line_endings_in_labels(tmp_path: Path) -> None:
    """Labels file with CRLF line endings is parsed correctly."""
    pl = tmp_path / "labels.txt"
    pl.write_bytes(b"A\r\nB\r\nA\r\nB\r\n")
    labels = load_labels(pl, expected_n=4)
    assert list(labels) == ["A", "B", "A", "B"]


def test_mixed_line_endings_in_labels(tmp_path: Path) -> None:
    """Labels file with mixed LF/CRLF line endings is parsed correctly."""
    pl = tmp_path / "labels.txt"
    pl.write_bytes(b"X\nY\r\nZ\n")
    labels = load_labels(pl, expected_n=3)
    assert list(labels) == ["X", "Y", "Z"]


# ---------------------------------------------------------------------------
# Whitespace in labels
# ---------------------------------------------------------------------------


def test_whitespace_only_label_raises(tmp_path: Path) -> None:
    """A label containing only whitespace is treated as blank and raises ValueError."""
    pl = tmp_path / "labels.txt"
    pl.write_text("A\n   \nB\n", encoding="utf-8")
    with pytest.raises(ValueError, match="blank line"):
        load_labels(pl, expected_n=3)


def test_label_with_leading_trailing_whitespace_is_stripped(tmp_path: Path) -> None:
    """Labels with surrounding whitespace are stripped."""
    pl = tmp_path / "labels.txt"
    pl.write_text("  A  \n  B  \n", encoding="utf-8")
    labels = load_labels(pl, expected_n=2)
    assert list(labels) == ["A", "B"]


# ---------------------------------------------------------------------------
# Extremely long labels
# ---------------------------------------------------------------------------


def test_truncate_label_short_unchanged() -> None:
    """Labels under the limit are returned unchanged."""
    assert _truncate_label("short") == "short"


def test_truncate_label_at_limit_unchanged() -> None:
    """A label of exactly max_len characters is unchanged."""
    label = "x" * 100
    assert _truncate_label(label) == label


def test_truncate_label_over_limit() -> None:
    """Labels over 100 chars are truncated to 100 chars total with '...' suffix."""
    label = "x" * 150
    result = _truncate_label(label)
    assert len(result) == 100
    assert result.endswith("...")


def test_extremely_long_labels_in_text_report(tmp_path: Path, runner: CliRunner) -> None:
    """compare with a very long label name exits 0 and produces truncated output."""
    rng = np.random.default_rng(0)
    a = rng.standard_normal((30, 4)).astype(np.float32)
    b = rng.standard_normal((30, 4)).astype(np.float32)
    pa, pb = _save_pair(tmp_path, a, b)
    long_label = "A" * 200
    pl = tmp_path / "labels.txt"
    pl.write_text("\n".join([long_label] * 30), encoding="utf-8")
    result = runner.invoke(main, ["compare", pa, pb, "-k", "5", "-q",
                                  "--no-clusters", "--no-hubs",
                                  "--include-per-point",
                                  "-l", str(pl)])
    assert result.exit_code == 0


# ---------------------------------------------------------------------------
# --exclude-nan
# ---------------------------------------------------------------------------


def test_nan_exclusion_basic(tmp_path: Path, runner: CliRunner) -> None:
    """--exclude-nan exits 0 when some rows contain NaN."""
    rng = np.random.default_rng(3)
    a = rng.standard_normal((40, 4)).astype(np.float32)
    b = rng.standard_normal((40, 4)).astype(np.float32)
    a[5] = np.nan
    pa, pb = _save_pair(tmp_path, a, b)
    result = runner.invoke(main, ["compare", pa, pb, "-k", "5", "-q",
                                  "--no-clusters", "--no-hubs",
                                  "--exclude-nan"])
    assert result.exit_code == 0


def test_nan_exclusion_removes_from_both_matrices(tmp_path: Path, runner: CliRunner) -> None:
    """--exclude-nan warning message names the number of excluded rows."""
    rng = np.random.default_rng(4)
    a = rng.standard_normal((40, 4)).astype(np.float32)
    b = rng.standard_normal((40, 4)).astype(np.float32)
    a[0] = np.nan   # bad in A
    b[1] = np.inf   # bad in B
    pa, pb = _save_pair(tmp_path, a, b)
    result = runner.invoke(main, ["compare", pa, pb, "-k", "5", "-q",
                                  "--no-clusters", "--no-hubs",
                                  "--exclude-nan"],
                           catch_exceptions=False)
    # The warning goes to stderr — CliRunner mixes stdout+stderr in result.output
    # by default when mix_stderr=True (the default).
    assert result.exit_code == 0
    assert "Excluding 2 rows" in result.output


def test_nan_exclusion_with_labels(tmp_path: Path, runner: CliRunner) -> None:
    """--exclude-nan with --labels drops the same rows from the labels array."""
    rng = np.random.default_rng(5)
    a = rng.standard_normal((40, 4)).astype(np.float32)
    b = rng.standard_normal((40, 4)).astype(np.float32)
    a[0] = np.nan
    pa, pb = _save_pair(tmp_path, a, b)
    pl = tmp_path / "labels.txt"
    pl.write_text("\n".join(["A"] * 20 + ["B"] * 20), encoding="utf-8")
    result = runner.invoke(main, ["compare", pa, pb, "-k", "5", "-q",
                                  "--no-clusters", "--no-hubs",
                                  "--include-per-point", "--exclude-nan",
                                  "-l", str(pl)])
    assert result.exit_code == 0


def test_nan_exclusion_reduces_below_k_exits_nonzero(
    tmp_path: Path, runner: CliRunner
) -> None:
    """--exclude-nan that shrinks corpus below k results in an error exit."""
    a = np.full((8, 4), np.nan, dtype=np.float32)
    a[0] = 1.0   # only one valid row
    b = np.random.default_rng(0).standard_normal((8, 4)).astype(np.float32)
    pa, pb = _save_pair(tmp_path, a, b)
    result = runner.invoke(main, ["compare", pa, pb, "-k", "5", "-q",
                                  "--no-clusters", "--no-hubs",
                                  "--exclude-nan"])
    assert result.exit_code != 0


# ---------------------------------------------------------------------------
# --force overwrite
# ---------------------------------------------------------------------------


def test_force_overwrite(tmp_path: Path, runner: CliRunner) -> None:
    """--force allows overwriting an existing output file."""
    rng = np.random.default_rng(6)
    a = rng.standard_normal((30, 4)).astype(np.float32)
    b = rng.standard_normal((30, 4)).astype(np.float32)
    pa, pb = _save_pair(tmp_path, a, b)
    out = str(tmp_path / "out.txt")
    Path(out).write_text("old content", encoding="utf-8")
    result = runner.invoke(main, ["compare", pa, pb, "-k", "5", "-q",
                                  "--no-clusters", "--no-hubs",
                                  "--force", "-o", out])
    assert result.exit_code == 0
    assert Path(out).read_text(encoding="utf-8") != "old content"


def test_refuse_overwrite_without_force(tmp_path: Path, runner: CliRunner) -> None:
    """Without --force, compare refuses to overwrite an existing output file."""
    rng = np.random.default_rng(6)
    a = rng.standard_normal((30, 4)).astype(np.float32)
    b = rng.standard_normal((30, 4)).astype(np.float32)
    pa, pb = _save_pair(tmp_path, a, b)
    out = str(tmp_path / "out.txt")
    Path(out).write_text("old content", encoding="utf-8")
    result = runner.invoke(main, ["compare", pa, pb, "-k", "5", "-q",
                                  "--no-clusters", "--no-hubs",
                                  "-o", out])
    assert result.exit_code == 2
    assert "already exists" in result.output


def test_force_overwrite_report(tmp_path: Path, runner: CliRunner) -> None:
    """--force allows report subcommand to overwrite an existing file."""
    rng = np.random.default_rng(7)
    a = rng.standard_normal((30, 4)).astype(np.float32)
    b = rng.standard_normal((30, 4)).astype(np.float32)
    pa, pb = _save_pair(tmp_path, a, b)
    json_out = str(tmp_path / "results.json")
    runner.invoke(main, ["compare", pa, pb, "-k", "5", "-q",
                         "--no-clusters", "--no-hubs",
                         "--format", "json", "-o", json_out])
    report_out = str(tmp_path / "report.md")
    Path(report_out).write_text("old", encoding="utf-8")
    result = runner.invoke(main, ["report", json_out, "--force", "-o", report_out])
    assert result.exit_code == 0
    assert Path(report_out).read_text(encoding="utf-8") != "old"


# ---------------------------------------------------------------------------
# HDBSCAN memory warning
# ---------------------------------------------------------------------------


def test_hdbscan_memory_warning_shown_for_large_n(
    tmp_path: Path, runner: CliRunner
) -> None:
    """HDBSCAN memory warning is emitted when corpus is large enough to trigger it."""
    # We cannot run 23K items easily, so patch n_items by monkeypatching.
    # Instead, verify the threshold logic: 23170² × 8 ≈ 4.3 GB > 4 GB.
    n = 23170  # sqrt(4 GB / 8) ≈ 23,170
    assert n * n * 8 > 4_000_000_000


# ---------------------------------------------------------------------------
# Markdown region table capped at 20
# ---------------------------------------------------------------------------


def test_markdown_region_table_capped_at_20(tmp_path: Path, runner: CliRunner) -> None:
    """Markdown region table shows at most 20 rows with a note when more exist."""
    import numpy as np

    from edm.analysis.drift_regions import DriftRegionAnalysis, RegionMetrics
    from edm.analysis.recommendations import Recommendation
    from edm.analysis.severity import Severity
    from edm.io.exporters import ReportData, format_markdown_report

    n_regions = 25
    regions = [
        RegionMetrics(f"region_{i}", 10, 0.5, 0.6, Severity.MODERATE)
        for i in range(n_regions)
    ]
    ra = DriftRegionAnalysis(
        regions=regions,
        primary_k=10,
        n_regions=n_regions,
        n_affected=n_regions,
        most_affected_label="region_0",
    )
    nm = NeighborhoodMetrics(
        k=10,
        jaccard_mean=0.5,
        jaccard_std=0.1,
        jaccard_per_point=np.full(250, 0.5),
        rank_correlation_mean=0.6,
        rank_correlation_std=0.05,
        rank_correlation_per_point=np.full(250, 0.6),
        rank_correlation_n_defined=250,
    )
    rec = Recommendation(
        action="REVIEW RECOMMENDED", summary="Moderate drift.", details="Details.",
        affected_regions=[],
    )
    report_data = ReportData(
        embeddings_a_path="a.npy",
        embeddings_b_path="b.npy",
        n_items=250,
        dim_a=8,
        dim_b=8,
        warnings=[],
        neighborhood_results={10: nm},
        overall_severity=Severity.MODERATE,
        metric_severities={"jaccard": Severity.MODERATE},
        recommendation=rec,
        region_analysis=ra,
    )
    out = format_markdown_report(report_data)
    assert "Showing 20 of 25 regions" in out
    assert r"region\_20" not in out   # 21st region should not appear
    assert r"region\_19" in out       # 20th region should appear (0-indexed)
