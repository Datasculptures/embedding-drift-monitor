"""Tests for the `edm report` subcommand."""

from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from edm.cli import main


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


@pytest.fixture
def json_results(tmp_path: Path) -> str:
    """Produce a valid JSON results file via edm compare."""
    rng = np.random.default_rng(42)
    a = rng.standard_normal((60, 8)).astype(np.float32)
    b = rng.standard_normal((60, 8)).astype(np.float32)
    pa = str(tmp_path / "a.npy")
    pb = str(tmp_path / "b.npy")
    np.save(pa, a)
    np.save(pb, b)
    out = str(tmp_path / "results.json")
    r2 = CliRunner()
    result = r2.invoke(
        main,
        ["compare", pa, pb, "-k", "5", "--format", "json", "--include-per-point", "-q", "-o", out],
    )
    assert result.exit_code == 0, result.output
    return out


# ---------------------------------------------------------------------------
# report --format markdown
# ---------------------------------------------------------------------------


def test_report_markdown_exits_zero(runner: CliRunner, json_results: str) -> None:
    """edm report produces markdown and exits 0."""
    result = runner.invoke(main, ["report", json_results, "--format", "markdown"])
    assert result.exit_code == 0, result.output


def test_report_markdown_contains_title(runner: CliRunner, json_results: str) -> None:
    """Markdown output contains the report title."""
    result = runner.invoke(main, ["report", json_results, "--format", "markdown"])
    assert "# Embedding Drift Monitor" in result.output


def test_report_markdown_is_default(runner: CliRunner, json_results: str) -> None:
    """Default format for edm report is markdown."""
    result = runner.invoke(main, ["report", json_results])
    assert result.exit_code == 0
    assert "# Embedding Drift Monitor" in result.output


# ---------------------------------------------------------------------------
# report --format text
# ---------------------------------------------------------------------------


def test_report_text_exits_zero(runner: CliRunner, json_results: str) -> None:
    """edm report --format text exits 0."""
    result = runner.invoke(main, ["report", json_results, "--format", "text"])
    assert result.exit_code == 0, result.output


def test_report_text_contains_header(runner: CliRunner, json_results: str) -> None:
    """Text output contains the separator header."""
    result = runner.invoke(main, ["report", json_results, "--format", "text"])
    assert "Embedding Drift Monitor" in result.output


# ---------------------------------------------------------------------------
# Error cases
# ---------------------------------------------------------------------------


def test_report_malformed_json_exits_2(runner: CliRunner, tmp_path: Path) -> None:
    """edm report with malformed JSON exits 2."""
    bad = tmp_path / "bad.json"
    bad.write_text("{ not valid json }", encoding="utf-8")
    result = runner.invoke(main, ["report", str(bad)])
    assert result.exit_code == 2


def test_report_missing_key_exits_2(runner: CliRunner, tmp_path: Path) -> None:
    """edm report with JSON missing required keys exits 2."""
    bad = tmp_path / "bad.json"
    bad.write_text('{"version": "4.0"}', encoding="utf-8")
    result = runner.invoke(main, ["report", str(bad)])
    assert result.exit_code == 2


def test_report_output_file_written(runner: CliRunner, json_results: str, tmp_path: Path) -> None:
    """edm report writes output to the specified file."""
    out = str(tmp_path / "report.md")
    result = runner.invoke(
        main, ["report", json_results, "--format", "markdown", "-o", out]
    )
    assert result.exit_code == 0, result.output
    assert Path(out).exists()
    assert "# Embedding Drift Monitor" in Path(out).read_text(encoding="utf-8")


def test_report_refuses_overwrite(runner: CliRunner, json_results: str, tmp_path: Path) -> None:
    """edm report refuses to overwrite an existing output file."""
    out = tmp_path / "existing.md"
    out.write_text("existing", encoding="utf-8")
    result = runner.invoke(
        main, ["report", json_results, "--format", "markdown", "-o", str(out)]
    )
    assert result.exit_code == 2
