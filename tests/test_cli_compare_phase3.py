"""Tests for Phase 3 CLI options: --no-clusters, --no-hubs, --min-cluster-size."""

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
    """Two compatible .npy files (120 items, 12 dims) for Phase 3 CLI tests."""
    rng = np.random.default_rng(42)
    a = rng.standard_normal((120, 12)).astype(np.float32)
    b = rng.standard_normal((120, 12)).astype(np.float32)
    pa = str(tmp_path / "a.npy")
    pb = str(tmp_path / "b.npy")
    np.save(pa, a)
    np.save(pb, b)
    return pa, pb


# ---------------------------------------------------------------------------
# Default behaviour (clusters + hubs included)
# ---------------------------------------------------------------------------


def test_default_includes_cluster_section(runner: CliRunner, npy_pair: tuple[str, str]) -> None:
    """Default run includes cluster_stability in JSON output."""
    pa, pb = npy_pair
    result = runner.invoke(
        main, ["compare", pa, pb, "-k", "5", "--format", "json", "-q"]
    )
    assert result.exit_code == 0, result.output
    parsed = json.loads(result.output)
    assert "cluster_stability" in parsed["metrics"]


def test_default_includes_hubness_section(runner: CliRunner, npy_pair: tuple[str, str]) -> None:
    """Default run includes hubness_shift in JSON output."""
    pa, pb = npy_pair
    result = runner.invoke(
        main, ["compare", pa, pb, "-k", "5", "--format", "json", "-q"]
    )
    assert result.exit_code == 0, result.output
    parsed = json.loads(result.output)
    assert "hubness_shift" in parsed["metrics"]


def test_default_json_version_is_3(runner: CliRunner, npy_pair: tuple[str, str]) -> None:
    """JSON output version is '3.0'."""
    pa, pb = npy_pair
    result = runner.invoke(
        main, ["compare", pa, pb, "-k", "5", "--format", "json", "-q"]
    )
    assert json.loads(result.output)["version"] == "3.0"


# ---------------------------------------------------------------------------
# --no-clusters
# ---------------------------------------------------------------------------


def test_no_clusters_omits_cluster_section(runner: CliRunner, npy_pair: tuple[str, str]) -> None:
    """--no-clusters removes cluster_stability from JSON output."""
    pa, pb = npy_pair
    result = runner.invoke(
        main, ["compare", pa, pb, "-k", "5", "--format", "json", "-q", "--no-clusters"]
    )
    assert result.exit_code == 0, result.output
    parsed = json.loads(result.output)
    assert "cluster_stability" not in parsed["metrics"]


def test_no_clusters_exits_zero(runner: CliRunner, npy_pair: tuple[str, str]) -> None:
    """--no-clusters exits 0."""
    pa, pb = npy_pair
    result = runner.invoke(
        main, ["compare", pa, pb, "-k", "5", "-q", "--no-clusters"]
    )
    assert result.exit_code == 0, result.output


# ---------------------------------------------------------------------------
# --no-hubs
# ---------------------------------------------------------------------------


def test_no_hubs_omits_hubness_section(runner: CliRunner, npy_pair: tuple[str, str]) -> None:
    """--no-hubs removes hubness_shift from JSON output."""
    pa, pb = npy_pair
    result = runner.invoke(
        main, ["compare", pa, pb, "-k", "5", "--format", "json", "-q", "--no-hubs"]
    )
    assert result.exit_code == 0, result.output
    parsed = json.loads(result.output)
    assert "hubness_shift" not in parsed["metrics"]


def test_no_hubs_exits_zero(runner: CliRunner, npy_pair: tuple[str, str]) -> None:
    """--no-hubs exits 0."""
    pa, pb = npy_pair
    result = runner.invoke(
        main, ["compare", pa, pb, "-k", "5", "-q", "--no-hubs"]
    )
    assert result.exit_code == 0, result.output


# ---------------------------------------------------------------------------
# --no-clusters --no-hubs combined
# ---------------------------------------------------------------------------


def test_no_clusters_no_hubs_combined(runner: CliRunner, npy_pair: tuple[str, str]) -> None:
    """--no-clusters --no-hubs skips both Phase 3 metrics."""
    pa, pb = npy_pair
    result = runner.invoke(
        main,
        ["compare", pa, pb, "-k", "5", "--format", "json", "-q", "--no-clusters", "--no-hubs"],
    )
    assert result.exit_code == 0, result.output
    parsed = json.loads(result.output)
    assert "cluster_stability" not in parsed["metrics"]
    assert "hubness_shift" not in parsed["metrics"]


# ---------------------------------------------------------------------------
# --min-cluster-size
# ---------------------------------------------------------------------------


def test_min_cluster_size_stored_in_output(runner: CliRunner, npy_pair: tuple[str, str]) -> None:
    """--min-cluster-size value is reflected in JSON output."""
    pa, pb = npy_pair
    result = runner.invoke(
        main,
        ["compare", pa, pb, "-k", "5", "--format", "json", "-q", "--min-cluster-size", "8"],
    )
    assert result.exit_code == 0, result.output
    parsed = json.loads(result.output)
    assert parsed["metrics"]["cluster_stability"]["min_cluster_size"] == 8


# ---------------------------------------------------------------------------
# Cluster section fields
# ---------------------------------------------------------------------------


def test_cluster_section_has_ari(runner: CliRunner, npy_pair: tuple[str, str]) -> None:
    """cluster_stability JSON section contains ari field."""
    pa, pb = npy_pair
    result = runner.invoke(
        main, ["compare", pa, pb, "-k", "5", "--format", "json", "-q"]
    )
    cs = json.loads(result.output)["metrics"]["cluster_stability"]
    assert "ari" in cs
    assert isinstance(cs["ari"], float)


def test_cluster_section_has_noise_fields(runner: CliRunner, npy_pair: tuple[str, str]) -> None:
    """cluster_stability JSON section has n_noise_a and n_noise_b fields."""
    pa, pb = npy_pair
    result = runner.invoke(
        main, ["compare", pa, pb, "-k", "5", "--format", "json", "-q"]
    )
    cs = json.loads(result.output)["metrics"]["cluster_stability"]
    assert "n_noise_a" in cs
    assert "n_noise_b" in cs


# ---------------------------------------------------------------------------
# Hubness section fields
# ---------------------------------------------------------------------------


def test_hubness_section_has_correlation(runner: CliRunner, npy_pair: tuple[str, str]) -> None:
    """hubness_shift JSON section contains hubness_correlation field."""
    pa, pb = npy_pair
    result = runner.invoke(
        main, ["compare", pa, pb, "-k", "5", "--format", "json", "-q"]
    )
    hs = json.loads(result.output)["metrics"]["hubness_shift"]
    assert "hubness_correlation" in hs


def test_hubness_section_has_skewness(runner: CliRunner, npy_pair: tuple[str, str]) -> None:
    """hubness_shift JSON section contains skewness_a and skewness_b."""
    pa, pb = npy_pair
    result = runner.invoke(
        main, ["compare", pa, pb, "-k", "5", "--format", "json", "-q"]
    )
    hs = json.loads(result.output)["metrics"]["hubness_shift"]
    assert "skewness_a" in hs
    assert "skewness_b" in hs


def test_hubness_section_k_matches_largest_k(
    runner: CliRunner, npy_pair: tuple[str, str]
) -> None:
    """hubness_shift.k equals the largest k value used."""
    pa, pb = npy_pair
    result = runner.invoke(
        main, ["compare", pa, pb, "-k", "5,10", "--format", "json", "-q"]
    )
    hs = json.loads(result.output)["metrics"]["hubness_shift"]
    assert hs["k"] == 10


# ---------------------------------------------------------------------------
# Text output includes cluster and hubness sections
# ---------------------------------------------------------------------------


def test_text_output_includes_cluster_header(
    runner: CliRunner, npy_pair: tuple[str, str]
) -> None:
    """Text output contains the cluster stability section header."""
    pa, pb = npy_pair
    result = runner.invoke(main, ["compare", pa, pb, "-k", "5", "-q"])
    assert "Cluster Membership Stability" in result.output


def test_text_output_includes_hubness_header(
    runner: CliRunner, npy_pair: tuple[str, str]
) -> None:
    """Text output contains the hubness shift section header."""
    pa, pb = npy_pair
    result = runner.invoke(main, ["compare", pa, pb, "-k", "5", "-q"])
    assert "Hubness Shift" in result.output


def test_text_no_clusters_omits_cluster_header(
    runner: CliRunner, npy_pair: tuple[str, str]
) -> None:
    """--no-clusters removes cluster section from text output."""
    pa, pb = npy_pair
    result = runner.invoke(main, ["compare", pa, pb, "-k", "5", "-q", "--no-clusters"])
    assert "Cluster Membership Stability" not in result.output
