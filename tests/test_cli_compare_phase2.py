"""Tests for Phase 2 CLI options: --format, --sample-size, --seed, --no-distance, etc."""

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
    """Two compatible .npy files (100 items, 16 dims) for CLI tests."""
    rng = np.random.default_rng(42)
    a = rng.standard_normal((100, 16))
    b = rng.standard_normal((100, 16))
    pa = str(tmp_path / "a.npy")
    pb = str(tmp_path / "b.npy")
    np.save(pa, a)
    np.save(pb, b)
    return pa, pb


# ---------------------------------------------------------------------------
# --format json
# ---------------------------------------------------------------------------


def test_format_json_exits_zero(runner: CliRunner, npy_pair: tuple[str, str]) -> None:
    """--format json exits 0."""
    pa, pb = npy_pair
    result = runner.invoke(main, ["compare", pa, pb, "-k", "5", "--format", "json", "-q"])
    assert result.exit_code == 0, result.output


def test_format_json_output_valid(runner: CliRunner, npy_pair: tuple[str, str]) -> None:
    """--format json produces parseable JSON."""
    pa, pb = npy_pair
    result = runner.invoke(main, ["compare", pa, pb, "-k", "5", "--format", "json", "-q"])
    parsed = json.loads(result.output)
    assert "metrics" in parsed
    assert "neighborhood" in parsed["metrics"]


def test_format_json_has_version(runner: CliRunner, npy_pair: tuple[str, str]) -> None:
    """JSON output includes a version key."""
    pa, pb = npy_pair
    result = runner.invoke(main, ["compare", pa, pb, "-k", "5", "--format", "json", "-q"])
    assert json.loads(result.output)["version"] == "3.0"


def test_format_json_has_severity(runner: CliRunner, npy_pair: tuple[str, str]) -> None:
    """JSON output includes overall_severity."""
    pa, pb = npy_pair
    result = runner.invoke(main, ["compare", pa, pb, "-k", "5", "--format", "json", "-q"])
    parsed = json.loads(result.output)
    assert "overall_severity" in parsed
    assert parsed["overall_severity"] in ("LOW", "MODERATE", "HIGH", "CRITICAL")


# ---------------------------------------------------------------------------
# --format text (default, backward compat)
# ---------------------------------------------------------------------------


def test_format_text_is_default(runner: CliRunner, npy_pair: tuple[str, str]) -> None:
    """Default format is text (not JSON)."""
    pa, pb = npy_pair
    result = runner.invoke(main, ["compare", pa, pb, "-k", "5", "-q"])
    assert result.exit_code == 0
    assert result.output.strip().startswith("=")


# ---------------------------------------------------------------------------
# --no-distance / --no-geometry
# ---------------------------------------------------------------------------


def test_no_distance_skips_ks(runner: CliRunner, npy_pair: tuple[str, str]) -> None:
    """--no-distance omits the KS section from text output."""
    pa, pb = npy_pair
    result = runner.invoke(main, ["compare", pa, pb, "-k", "5", "--no-distance"])
    assert result.exit_code == 0
    assert "KS" not in result.output


def test_no_geometry_skips_mantel(runner: CliRunner, npy_pair: tuple[str, str]) -> None:
    """--no-geometry omits the Mantel section from text output."""
    pa, pb = npy_pair
    result = runner.invoke(main, ["compare", pa, pb, "-k", "5", "--no-geometry"])
    assert result.exit_code == 0
    assert "Mantel" not in result.output


def test_no_distance_json_missing_key(runner: CliRunner, npy_pair: tuple[str, str]) -> None:
    """--no-distance excludes distance_distribution from JSON output."""
    pa, pb = npy_pair
    result = runner.invoke(
        main, ["compare", pa, pb, "-k", "5", "--format", "json", "--no-distance", "-q"]
    )
    parsed = json.loads(result.output)
    assert "distance_distribution" not in parsed["metrics"]


def test_no_geometry_json_missing_key(runner: CliRunner, npy_pair: tuple[str, str]) -> None:
    """--no-geometry excludes global_geometry from JSON output."""
    pa, pb = npy_pair
    result = runner.invoke(
        main, ["compare", pa, pb, "-k", "5", "--format", "json", "--no-geometry", "-q"]
    )
    parsed = json.loads(result.output)
    assert "global_geometry" not in parsed["metrics"]


def test_both_skip_flags_json(runner: CliRunner, npy_pair: tuple[str, str]) -> None:
    """--no-distance --no-geometry produces JSON with only neighborhood metrics."""
    pa, pb = npy_pair
    result = runner.invoke(
        main,
        ["compare", pa, pb, "-k", "5", "--format", "json", "--no-distance", "--no-geometry", "-q"],
    )
    assert result.exit_code == 0
    parsed = json.loads(result.output)
    assert "neighborhood" in parsed["metrics"]
    assert "distance_distribution" not in parsed["metrics"]
    assert "global_geometry" not in parsed["metrics"]


# ---------------------------------------------------------------------------
# --sample-size / --seed
# ---------------------------------------------------------------------------


def test_sample_size_accepted(runner: CliRunner, npy_pair: tuple[str, str]) -> None:
    """--sample-size is accepted and does not error."""
    pa, pb = npy_pair
    result = runner.invoke(main, ["compare", pa, pb, "-k", "5", "--sample-size", "100"])
    assert result.exit_code == 0


def test_seed_accepted(runner: CliRunner, npy_pair: tuple[str, str]) -> None:
    """--seed is accepted and does not error."""
    pa, pb = npy_pair
    result = runner.invoke(main, ["compare", pa, pb, "-k", "5", "--seed", "99"])
    assert result.exit_code == 0


def test_same_seed_deterministic(runner: CliRunner, npy_pair: tuple[str, str]) -> None:
    """Two runs with the same seed produce identical JSON output."""
    pa, pb = npy_pair
    args = ["compare", pa, pb, "-k", "5", "--format", "json", "--seed", "7", "-q"]
    r1 = runner.invoke(main, args)
    r2 = runner.invoke(main, args)
    assert r1.output == r2.output


# ---------------------------------------------------------------------------
# --include-per-point
# ---------------------------------------------------------------------------


def test_include_per_point_json(runner: CliRunner, npy_pair: tuple[str, str]) -> None:
    """--include-per-point adds per-point arrays to JSON output."""
    pa, pb = npy_pair
    result = runner.invoke(
        main, ["compare", pa, pb, "-k", "5", "--format", "json", "--include-per-point", "-q"]
    )
    assert result.exit_code == 0
    parsed = json.loads(result.output)
    entry = list(parsed["metrics"]["neighborhood"]["results"].values())[0]
    assert "jaccard_per_point" in entry
    assert isinstance(entry["jaccard_per_point"], list)


# ---------------------------------------------------------------------------
# --config
# ---------------------------------------------------------------------------


def test_config_file_accepted(
    runner: CliRunner, npy_pair: tuple[str, str], tmp_path: Path
) -> None:
    """--config with a valid TOML file exits 0."""
    config = tmp_path / "edm.toml"
    config.write_text("[thresholds.jaccard]\nlow_moderate = 0.7\n", encoding="utf-8")
    pa, pb = npy_pair
    result = runner.invoke(main, ["compare", pa, pb, "-k", "5", "--config", str(config)])
    assert result.exit_code == 0


# ---------------------------------------------------------------------------
# Output to file — still works with Phase 2 options
# ---------------------------------------------------------------------------


def test_output_file_json(
    runner: CliRunner, npy_pair: tuple[str, str], tmp_path: Path
) -> None:
    """JSON report is written to file when --output is given."""
    pa, pb = npy_pair
    out = str(tmp_path / "report.json")
    result = runner.invoke(
        main, ["compare", pa, pb, "-k", "5", "--format", "json", "-o", out, "-q"]
    )
    assert result.exit_code == 0
    content = Path(out).read_text(encoding="utf-8")
    parsed = json.loads(content)
    assert "metrics" in parsed


# ---------------------------------------------------------------------------
# Severity present in text report
# ---------------------------------------------------------------------------


def test_text_report_has_severity(runner: CliRunner, npy_pair: tuple[str, str]) -> None:
    """Text report includes overall severity in the header."""
    pa, pb = npy_pair
    result = runner.invoke(main, ["compare", pa, pb, "-k", "5"])
    assert result.exit_code == 0
    assert any(
        sev in result.output for sev in ("LOW", "MODERATE", "HIGH", "CRITICAL")
    )
