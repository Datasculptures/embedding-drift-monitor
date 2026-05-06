"""Performance regression tests.

Run with the default suite — the 1K test completes in < 10s on any
developer machine. Larger corpus tests are marked @pytest.mark.slow
and excluded from the default run.

Deselect slow tests: pytest -m "not slow"
Run only slow tests:  pytest -m slow
"""

import time
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from edm.cli import main


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


def _run_compare(tmp_path: Path, runner: CliRunner, n: int, dim: int) -> float:
    """Run `edm compare` on n × dim random matrices and return elapsed seconds."""
    rng = np.random.default_rng(0)
    a = rng.standard_normal((n, dim)).astype(np.float32)
    b = rng.standard_normal((n, dim)).astype(np.float32)
    pa = str(tmp_path / "a.npy")
    pb = str(tmp_path / "b.npy")
    np.save(pa, a)
    np.save(pb, b)

    t0 = time.perf_counter()
    result = runner.invoke(
        main,
        [
            "compare", pa, pb,
            "-k", "5,10",
            "-q",
            "--no-clusters",  # HDBSCAN is O(n²) — excluded from perf test
            "--no-hubs",
            "--sample-size", "2000",
        ],
    )
    elapsed = time.perf_counter() - t0
    assert result.exit_code == 0, result.output
    return elapsed


def test_performance_1k_corpus(tmp_path: Path, runner: CliRunner) -> None:
    """Full pipeline (minus HDBSCAN) on 1K × 768d completes within 10 seconds."""
    elapsed = _run_compare(tmp_path, runner, n=1000, dim=768)
    assert elapsed < 10.0, f"1K corpus took {elapsed:.1f}s — regression?"


@pytest.mark.slow
def test_performance_10k_corpus(tmp_path: Path, runner: CliRunner) -> None:
    """Full pipeline on 10K × 768d completes within 60 seconds."""
    elapsed = _run_compare(tmp_path, runner, n=10_000, dim=768)
    assert elapsed < 60.0, f"10K corpus took {elapsed:.1f}s — regression?"


@pytest.mark.slow
def test_performance_100k_corpus(tmp_path: Path, runner: CliRunner) -> None:
    """Full pipeline on 100K × 768d completes within 600 seconds (10 min)."""
    elapsed = _run_compare(tmp_path, runner, n=100_000, dim=768)
    assert elapsed < 600.0, f"100K corpus took {elapsed:.1f}s — regression?"
