"""Smoke tests verifying the package is importable and the CLI runs."""

from click.testing import CliRunner

import edm
from edm.cli import main


def test_package_has_version() -> None:
    """The package exposes a version string."""
    assert isinstance(edm.__version__, str)
    assert len(edm.__version__) > 0


def test_cli_version_flag() -> None:
    """The --version flag prints the version and exits cleanly."""
    runner = CliRunner()
    result = runner.invoke(main, ["--version"])
    assert result.exit_code == 0
    assert edm.__version__ in result.output


def test_cli_help() -> None:
    """The --help flag prints usage information."""
    runner = CliRunner()
    result = runner.invoke(main, ["--help"])
    assert result.exit_code == 0
    assert "Embedding Drift Monitor" in result.output


def test_compare_stub() -> None:
    """The compare subcommand prints a not-implemented message and exits 0."""
    runner = CliRunner()
    result = runner.invoke(main, ["compare"])
    assert result.exit_code == 0
    assert "Not yet implemented" in result.output
