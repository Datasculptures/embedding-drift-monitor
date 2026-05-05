"""Tests for Phase 4 additions to the `edm compare` subcommand."""

import json
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from edm.cli import main


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


@pytest.fixture
def npy_pair(tmp_path: Path) -> tuple[str, str]:
    """Return (a.npy, b.npy) paths for a 60-item corpus."""
    rng = np.random.default_rng(7)
    a = rng.standard_normal((60, 8)).astype(np.float32)
    b = rng.standard_normal((60, 8)).astype(np.float32)
    pa = str(tmp_path / "a.npy")
    pb = str(tmp_path / "b.npy")
    np.save(pa, a)
    np.save(pb, b)
    return pa, pb


@pytest.fixture
def labels_file(tmp_path: Path) -> str:
    """Return path to a labels file with 30 A's and 30 B's."""
    pl = tmp_path / "labels.txt"
    pl.write_text("\n".join(["A"] * 30 + ["B"] * 30), encoding="utf-8")
    return str(pl)


@pytest.fixture
def metadata_csv(tmp_path: Path) -> str:
    """Return path to a CSV metadata file with 60 rows."""
    rows = ["category,score"]
    for i in range(60):
        rows.append(f"cat_{i % 3},{i * 0.1:.1f}")
    pm = tmp_path / "meta.csv"
    pm.write_text("\n".join(rows), encoding="utf-8")
    return str(pm)


@pytest.fixture
def metadata_json(tmp_path: Path) -> str:
    """Return path to a JSON metadata file (array of objects, 60 entries)."""
    records = [{"category": f"cat_{i % 3}", "score": i * 0.1} for i in range(60)]
    pm = tmp_path / "meta.json"
    pm.write_text(json.dumps(records), encoding="utf-8")
    return str(pm)


# ---------------------------------------------------------------------------
# compare with --labels — text output
# ---------------------------------------------------------------------------


def test_compare_with_labels_exits_zero(
    runner: CliRunner,
    npy_pair: tuple[str, str],
    labels_file: str,
) -> None:
    """compare with --labels exits 0."""
    pa, pb = npy_pair
    result = runner.invoke(
        main, ["compare", pa, pb, "-k", "5", "-q", "-l", labels_file]
    )
    assert result.exit_code == 0, result.output


def test_compare_with_labels_text_contains_regions(
    runner: CliRunner,
    npy_pair: tuple[str, str],
    labels_file: str,
) -> None:
    """compare with --labels (text format) includes Drift Regions section."""
    pa, pb = npy_pair
    result = runner.invoke(
        main, ["compare", pa, pb, "-k", "5", "-q", "-l", labels_file]
    )
    assert "Drift Regions" in result.output


def test_compare_with_labels_text_contains_recommendation(
    runner: CliRunner,
    npy_pair: tuple[str, str],
    labels_file: str,
) -> None:
    """compare with --labels (text) includes Recommendation section."""
    pa, pb = npy_pair
    result = runner.invoke(
        main, ["compare", pa, pb, "-k", "5", "-q", "-l", labels_file]
    )
    assert "Recommendation" in result.output


def test_compare_with_labels_text_label_names_present(
    runner: CliRunner,
    npy_pair: tuple[str, str],
    labels_file: str,
) -> None:
    """compare text output contains both label group names."""
    pa, pb = npy_pair
    result = runner.invoke(
        main, ["compare", pa, pb, "-k", "5", "-q", "-l", labels_file]
    )
    assert "A" in result.output
    assert "B" in result.output


# ---------------------------------------------------------------------------
# compare with --labels — JSON output
# ---------------------------------------------------------------------------


def test_compare_labels_json_has_regions_key(
    runner: CliRunner,
    npy_pair: tuple[str, str],
    labels_file: str,
) -> None:
    """compare --labels --format json includes 'regions' key."""
    pa, pb = npy_pair
    result = runner.invoke(
        main,
        ["compare", pa, pb, "-k", "5", "--format", "json", "-q", "-l", labels_file],
    )
    assert result.exit_code == 0, result.output
    doc = json.loads(result.output)
    assert "regions" in doc


def test_compare_labels_json_regions_n_regions(
    runner: CliRunner,
    npy_pair: tuple[str, str],
    labels_file: str,
) -> None:
    """JSON output with labels has n_regions == 2 (A and B)."""
    pa, pb = npy_pair
    result = runner.invoke(
        main,
        ["compare", pa, pb, "-k", "5", "--format", "json", "-q", "-l", labels_file],
    )
    doc = json.loads(result.output)
    assert doc["regions"]["n_regions"] == 2


def test_compare_labels_json_has_recommendation(
    runner: CliRunner,
    npy_pair: tuple[str, str],
    labels_file: str,
) -> None:
    """JSON output with labels includes 'recommendation' key."""
    pa, pb = npy_pair
    result = runner.invoke(
        main,
        ["compare", pa, pb, "-k", "5", "--format", "json", "-q", "-l", labels_file],
    )
    doc = json.loads(result.output)
    assert "recommendation" in doc
    assert "action" in doc["recommendation"]


def test_compare_json_version_is_4(
    runner: CliRunner,
    npy_pair: tuple[str, str],
) -> None:
    """JSON output version is '4.0'."""
    pa, pb = npy_pair
    result = runner.invoke(
        main, ["compare", pa, pb, "-k", "5", "--format", "json", "-q"]
    )
    assert result.exit_code == 0, result.output
    doc = json.loads(result.output)
    assert doc["version"] == "4.0"


# ---------------------------------------------------------------------------
# compare with --labels — markdown output
# ---------------------------------------------------------------------------


def test_compare_labels_markdown_exits_zero(
    runner: CliRunner,
    npy_pair: tuple[str, str],
    labels_file: str,
) -> None:
    """compare --labels --format markdown exits 0."""
    pa, pb = npy_pair
    result = runner.invoke(
        main,
        ["compare", pa, pb, "-k", "5", "--format", "markdown", "-q", "-l", labels_file],
    )
    assert result.exit_code == 0, result.output


def test_compare_labels_markdown_title(
    runner: CliRunner,
    npy_pair: tuple[str, str],
    labels_file: str,
) -> None:
    """Markdown output from compare contains the level-1 title."""
    pa, pb = npy_pair
    result = runner.invoke(
        main,
        ["compare", pa, pb, "-k", "5", "--format", "markdown", "-q", "-l", labels_file],
    )
    assert "# Embedding Drift Monitor" in result.output


def test_compare_labels_markdown_regions_section(
    runner: CliRunner,
    npy_pair: tuple[str, str],
    labels_file: str,
) -> None:
    """Markdown output from compare with labels contains Drift Regions section."""
    pa, pb = npy_pair
    result = runner.invoke(
        main,
        ["compare", pa, pb, "-k", "5", "--format", "markdown", "-q", "-l", labels_file],
    )
    assert "## Drift Regions" in result.output


def test_compare_labels_markdown_recommendation_section(
    runner: CliRunner,
    npy_pair: tuple[str, str],
    labels_file: str,
) -> None:
    """Markdown output from compare with labels contains Recommendation section."""
    pa, pb = npy_pair
    result = runner.invoke(
        main,
        ["compare", pa, pb, "-k", "5", "--format", "markdown", "-q", "-l", labels_file],
    )
    assert "## Recommendation" in result.output


# ---------------------------------------------------------------------------
# compare without labels — recommendation still present
# ---------------------------------------------------------------------------


def test_compare_no_labels_text_has_recommendation(
    runner: CliRunner,
    npy_pair: tuple[str, str],
) -> None:
    """compare without --labels still includes Recommendation in text output."""
    pa, pb = npy_pair
    result = runner.invoke(
        main, ["compare", pa, pb, "-k", "5", "-q"]
    )
    assert result.exit_code == 0, result.output
    assert "Recommendation" in result.output


def test_compare_no_labels_text_no_regions(
    runner: CliRunner,
    npy_pair: tuple[str, str],
) -> None:
    """compare without --labels has no Drift Regions section in text output."""
    pa, pb = npy_pair
    result = runner.invoke(
        main, ["compare", pa, pb, "-k", "5", "-q"]
    )
    assert "Drift Regions" not in result.output


def test_compare_no_labels_json_has_recommendation(
    runner: CliRunner,
    npy_pair: tuple[str, str],
) -> None:
    """compare without --labels includes recommendation key in JSON."""
    pa, pb = npy_pair
    result = runner.invoke(
        main, ["compare", pa, pb, "-k", "5", "--format", "json", "-q"]
    )
    doc = json.loads(result.output)
    assert "recommendation" in doc


def test_compare_no_labels_json_no_regions_key(
    runner: CliRunner,
    npy_pair: tuple[str, str],
) -> None:
    """compare without --labels has no 'regions' key in JSON."""
    pa, pb = npy_pair
    result = runner.invoke(
        main, ["compare", pa, pb, "-k", "5", "--format", "json", "-q"]
    )
    doc = json.loads(result.output)
    assert "regions" not in doc


# ---------------------------------------------------------------------------
# compare with --metadata
# ---------------------------------------------------------------------------


def test_compare_labels_and_csv_metadata_exits_zero(
    runner: CliRunner,
    npy_pair: tuple[str, str],
    labels_file: str,
    metadata_csv: str,
) -> None:
    """compare --labels --metadata (CSV) exits 0."""
    pa, pb = npy_pair
    result = runner.invoke(
        main,
        ["compare", pa, pb, "-k", "5", "-q", "-l", labels_file, "-m", metadata_csv],
    )
    assert result.exit_code == 0, result.output


def test_compare_labels_and_json_metadata_exits_zero(
    runner: CliRunner,
    npy_pair: tuple[str, str],
    labels_file: str,
    metadata_json: str,
) -> None:
    """compare --labels --metadata (JSON) exits 0."""
    pa, pb = npy_pair
    result = runner.invoke(
        main,
        ["compare", pa, pb, "-k", "5", "-q", "-l", labels_file, "-m", metadata_json],
    )
    assert result.exit_code == 0, result.output


# ---------------------------------------------------------------------------
# Error: mismatched labels count
# ---------------------------------------------------------------------------


def test_compare_label_count_mismatch_exits_2(
    runner: CliRunner,
    npy_pair: tuple[str, str],
    tmp_path: Path,
) -> None:
    """compare exits 2 when label count doesn't match n_items."""
    bad = tmp_path / "bad_labels.txt"
    bad.write_text("\n".join(["A"] * 10), encoding="utf-8")
    pa, pb = npy_pair
    result = runner.invoke(
        main, ["compare", pa, pb, "-k", "5", "-q", "-l", str(bad)]
    )
    assert result.exit_code == 2
