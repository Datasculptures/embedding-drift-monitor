"""Tests for the `edm identify-regions` subcommand."""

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
def npy_with_labels(tmp_path: Path) -> tuple[str, str, str]:
    """Return (a.npy, b.npy, labels.txt) paths for 60-item corpus."""
    rng = np.random.default_rng(42)
    a = rng.standard_normal((60, 8)).astype(np.float32)
    b = rng.standard_normal((60, 8)).astype(np.float32)
    pa = str(tmp_path / "a.npy")
    pb = str(tmp_path / "b.npy")
    np.save(pa, a)
    np.save(pb, b)
    labels = "\n".join(["A"] * 30 + ["B"] * 30)
    pl = str(tmp_path / "labels.txt")
    Path(pl).write_text(labels, encoding="utf-8")
    return pa, pb, pl


@pytest.fixture
def json_with_per_point(tmp_path: Path, npy_with_labels: tuple[str, str, str]) -> str:
    """Produce a JSON results file with --include-per-point."""
    pa, pb, _ = npy_with_labels
    out = str(tmp_path / "results.json")
    r2 = CliRunner()
    result = r2.invoke(
        main,
        ["compare", pa, pb, "-k", "5", "--format", "json", "--include-per-point", "-q", "-o", out],
    )
    assert result.exit_code == 0, result.output
    return out


@pytest.fixture
def json_without_per_point(tmp_path: Path, npy_with_labels: tuple[str, str, str]) -> str:
    """Produce a JSON results file WITHOUT --include-per-point."""
    pa, pb, _ = npy_with_labels
    out = str(tmp_path / "results_npp.json")
    r2 = CliRunner()
    result = r2.invoke(
        main,
        ["compare", pa, pb, "-k", "5", "--format", "json", "-q", "-o", out],
    )
    assert result.exit_code == 0, result.output
    return out


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------


def test_identify_regions_exits_zero(
    runner: CliRunner,
    json_with_per_point: str,
    npy_with_labels: tuple[str, str, str],
) -> None:
    """identify-regions exits 0 with valid JSON and labels."""
    _, _, pl = npy_with_labels
    result = runner.invoke(
        main, ["identify-regions", json_with_per_point, "-l", pl]
    )
    assert result.exit_code == 0, result.output


def test_identify_regions_text_contains_regions(
    runner: CliRunner,
    json_with_per_point: str,
    npy_with_labels: tuple[str, str, str],
) -> None:
    """identify-regions text output contains 'Drift Regions' section."""
    _, _, pl = npy_with_labels
    result = runner.invoke(
        main, ["identify-regions", json_with_per_point, "-l", pl]
    )
    assert "Drift Regions" in result.output


def test_identify_regions_json_output(
    runner: CliRunner,
    json_with_per_point: str,
    npy_with_labels: tuple[str, str, str],
) -> None:
    """identify-regions --format json produces valid JSON with regions."""
    _, _, pl = npy_with_labels
    result = runner.invoke(
        main, ["identify-regions", json_with_per_point, "-l", pl, "-f", "json"]
    )
    assert result.exit_code == 0, result.output
    parsed = json.loads(result.output)
    assert "regions" in parsed


def test_identify_regions_markdown_output(
    runner: CliRunner,
    json_with_per_point: str,
    npy_with_labels: tuple[str, str, str],
) -> None:
    """identify-regions --format markdown produces a markdown document."""
    _, _, pl = npy_with_labels
    result = runner.invoke(
        main, ["identify-regions", json_with_per_point, "-l", pl, "-f", "markdown"]
    )
    assert result.exit_code == 0
    assert "# Embedding Drift Monitor" in result.output


def test_identify_regions_labels_a_and_b_present(
    runner: CliRunner,
    json_with_per_point: str,
    npy_with_labels: tuple[str, str, str],
) -> None:
    """identify-regions output contains both label groups A and B."""
    _, _, pl = npy_with_labels
    result = runner.invoke(
        main, ["identify-regions", json_with_per_point, "-l", pl]
    )
    assert "A" in result.output
    assert "B" in result.output


# ---------------------------------------------------------------------------
# Error: no per-point arrays
# ---------------------------------------------------------------------------


def test_no_per_point_exits_2(
    runner: CliRunner,
    json_without_per_point: str,
    npy_with_labels: tuple[str, str, str],
) -> None:
    """identify-regions exits 2 when JSON has no per-point arrays."""
    _, _, pl = npy_with_labels
    result = runner.invoke(
        main, ["identify-regions", json_without_per_point, "-l", pl]
    )
    assert result.exit_code == 2


def test_no_per_point_message_mentions_include_per_point(
    runner: CliRunner,
    json_without_per_point: str,
    npy_with_labels: tuple[str, str, str],
) -> None:
    """Error message for missing per-point arrays mentions --include-per-point."""
    _, _, pl = npy_with_labels
    result = runner.invoke(
        main, ["identify-regions", json_without_per_point, "-l", pl]
    )
    assert "--include-per-point" in result.output


# ---------------------------------------------------------------------------
# Error: labels count mismatch
# ---------------------------------------------------------------------------


def test_labels_count_mismatch_exits_2(
    runner: CliRunner,
    json_with_per_point: str,
    tmp_path: Path,
) -> None:
    """identify-regions exits 2 when label count doesn't match corpus size."""
    bad_labels = tmp_path / "bad_labels.txt"
    bad_labels.write_text("\n".join(["A"] * 10), encoding="utf-8")
    result = runner.invoke(
        main, ["identify-regions", json_with_per_point, "-l", str(bad_labels)]
    )
    assert result.exit_code == 2


# ---------------------------------------------------------------------------
# Output file
# ---------------------------------------------------------------------------


def test_identify_regions_output_file(
    runner: CliRunner,
    json_with_per_point: str,
    npy_with_labels: tuple[str, str, str],
    tmp_path: Path,
) -> None:
    """identify-regions writes to output file when -o is specified."""
    _, _, pl = npy_with_labels
    out = str(tmp_path / "regions.txt")
    result = runner.invoke(
        main, ["identify-regions", json_with_per_point, "-l", pl, "-o", out]
    )
    assert result.exit_code == 0
    assert Path(out).exists()
