"""Tests for edm CLI compare and quick commands."""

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
    """Two compatible .npy files for use in CLI tests."""
    rng = np.random.default_rng(0)
    a = rng.standard_normal((50, 8))
    b = rng.standard_normal((50, 8))
    pa = str(tmp_path / "a.npy")
    pb = str(tmp_path / "b.npy")
    np.save(pa, a)
    np.save(pb, b)
    return pa, pb


@pytest.fixture
def mismatched_pair(tmp_path: Path) -> tuple[str, str]:
    """Two .npy files with different row counts."""
    rng = np.random.default_rng(1)
    pa = str(tmp_path / "a.npy")
    pb = str(tmp_path / "b.npy")
    np.save(pa, rng.standard_normal((50, 8)))
    np.save(pb, rng.standard_normal((40, 8)))
    return pa, pb


# ---------------------------------------------------------------------------
# compare — happy path
# ---------------------------------------------------------------------------


def test_compare_exits_zero(runner: CliRunner, npy_pair: tuple[str, str]) -> None:
    """compare with valid inputs exits 0."""
    pa, pb = npy_pair
    result = runner.invoke(main, ["compare", pa, pb, "-k", "5,10"])
    assert result.exit_code == 0, result.output


def test_compare_produces_output(runner: CliRunner, npy_pair: tuple[str, str]) -> None:
    """compare produces a non-empty text report on stdout."""
    pa, pb = npy_pair
    result = runner.invoke(main, ["compare", pa, pb, "-k", "5,10"])
    assert "Embedding Drift Monitor" in result.output
    assert "Jaccard" in result.output


def test_compare_k_values_in_output(runner: CliRunner, npy_pair: tuple[str, str]) -> None:
    """Only the specified k values appear in the report."""
    pa, pb = npy_pair
    result = runner.invoke(main, ["compare", pa, pb, "-k", "5,10"])
    assert "k=  5" in result.output
    assert "k= 10" in result.output
    assert "k= 25" not in result.output


def test_compare_output_file(runner: CliRunner, npy_pair: tuple[str, str], tmp_path: Path) -> None:
    """--output writes report to a file."""
    pa, pb = npy_pair
    out_file = str(tmp_path / "report.txt")
    result = runner.invoke(main, ["compare", pa, pb, "-k", "5", "-o", out_file])
    assert result.exit_code == 0
    assert Path(out_file).exists()
    content = Path(out_file).read_text(encoding="utf-8")
    assert "Embedding Drift Monitor" in content


def test_compare_refuses_overwrite(
    runner: CliRunner, npy_pair: tuple[str, str], tmp_path: Path
) -> None:
    """--output refuses to overwrite an existing file."""
    pa, pb = npy_pair
    out_file = tmp_path / "report.txt"
    out_file.write_text("existing", encoding="utf-8")
    result = runner.invoke(main, ["compare", pa, pb, "-k", "5", "-o", str(out_file)])
    assert result.exit_code != 0
    assert "already exists" in result.output or "already exists" in (result.stderr or "")


def test_compare_quiet_suppresses_progress(
    runner: CliRunner, npy_pair: tuple[str, str]
) -> None:
    """--quiet produces a clean report without extra progress noise on stdout."""
    pa, pb = npy_pair
    # CliRunner merges stderr into output by default; with --quiet nothing
    # beyond the actual report should appear
    result = runner.invoke(main, ["compare", pa, pb, "-k", "5", "--quiet"])
    assert result.exit_code == 0
    # Progress lines contain "Loading" / "Validating" — absent when quiet
    assert "Loading" not in result.output
    assert "Validating" not in result.output


# ---------------------------------------------------------------------------
# compare — error cases
# ---------------------------------------------------------------------------


def test_compare_missing_file(runner: CliRunner, tmp_path: Path) -> None:
    """compare with a missing file exits non-zero."""
    result = runner.invoke(main, ["compare", str(tmp_path / "nope.npy"), str(tmp_path / "b.npy")])
    assert result.exit_code != 0


def test_compare_mismatched_rows(
    runner: CliRunner, mismatched_pair: tuple[str, str]
) -> None:
    """compare with mismatched row counts exits with code 10."""
    pa, pb = mismatched_pair
    result = runner.invoke(main, ["compare", pa, pb, "-k", "5"])
    assert result.exit_code == 10


def test_compare_invalid_k_zero(runner: CliRunner, npy_pair: tuple[str, str]) -> None:
    """k=0 is rejected with exit code 2."""
    pa, pb = npy_pair
    result = runner.invoke(main, ["compare", pa, pb, "-k", "0,10"])
    assert result.exit_code == 2


def test_compare_k_too_large(runner: CliRunner, npy_pair: tuple[str, str]) -> None:
    """k >= n_items is rejected with exit code 2."""
    pa, pb = npy_pair
    # 50 items, k=50 is invalid (k must be < n_items)
    result = runner.invoke(main, ["compare", pa, pb, "-k", "50"])
    assert result.exit_code == 2


# ---------------------------------------------------------------------------
# quick command
# ---------------------------------------------------------------------------


def test_quick_exits_zero(runner: CliRunner, npy_pair: tuple[str, str]) -> None:
    """quick with valid inputs exits 0."""
    pa, pb = npy_pair
    result = runner.invoke(main, ["quick", pa, pb])
    assert result.exit_code == 0


def test_quick_single_line_output(runner: CliRunner, npy_pair: tuple[str, str]) -> None:
    """quick produces a single summary line."""
    pa, pb = npy_pair
    result = runner.invoke(main, ["quick", pa, pb])
    lines = [ln for ln in result.output.strip().splitlines() if ln.strip()]
    assert len(lines) == 1
    assert "k=10" in lines[0]


def test_quick_output_format(runner: CliRunner, npy_pair: tuple[str, str]) -> None:
    """quick output contains the metric label and a drift band."""
    pa, pb = npy_pair
    result = runner.invoke(main, ["quick", pa, pb])
    assert "Neighbourhood stability" in result.output
    assert any(label in result.output for label in ("LOW DRIFT", "MODERATE DRIFT", "HIGH DRIFT"))


def test_quick_mismatched_rows(
    runner: CliRunner, mismatched_pair: tuple[str, str]
) -> None:
    """quick with mismatched row counts exits non-zero."""
    pa, pb = mismatched_pair
    result = runner.invoke(main, ["quick", pa, pb])
    assert result.exit_code != 0


# ---------------------------------------------------------------------------
# _parse_k_values error paths
# ---------------------------------------------------------------------------


def test_compare_non_integer_k(runner: CliRunner, npy_pair: tuple[str, str]) -> None:
    """Non-integer k string exits with code 2."""
    pa, pb = npy_pair
    result = runner.invoke(main, ["compare", pa, pb, "-k", "abc,10"])
    assert result.exit_code == 2


def test_compare_empty_k_string(runner: CliRunner, npy_pair: tuple[str, str]) -> None:
    """Empty k string exits with code 2."""
    pa, pb = npy_pair
    result = runner.invoke(main, ["compare", pa, pb, "-k", ""])
    assert result.exit_code == 2


# ---------------------------------------------------------------------------
# compare — DegenerateInputError and ValueError via monkeypatch
# ---------------------------------------------------------------------------


def test_compare_degenerate_input_exits_11(
    runner: CliRunner, npy_pair: tuple[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """DegenerateInputError maps to exit code 11."""
    import edm.cli as cli_mod
    from edm.core.validation import DegenerateInputError

    def _raise_degen(*_: object) -> None:
        raise DegenerateInputError("degenerate")

    monkeypatch.setattr(cli_mod, "validate_embedding_pair", _raise_degen)
    pa, pb = npy_pair
    result = runner.invoke(main, ["compare", pa, pb, "-k", "5"])
    assert result.exit_code == 11


def test_compare_value_error_exits_2(
    runner: CliRunner, npy_pair: tuple[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unexpected ValueError in compare maps to exit code 2."""
    import edm.cli as cli_mod

    def _raise_ve(*_: object) -> None:
        raise ValueError("bad value")

    monkeypatch.setattr(cli_mod, "validate_embedding_pair", _raise_ve)
    pa, pb = npy_pair
    result = runner.invoke(main, ["compare", pa, pb, "-k", "5"])
    assert result.exit_code == 2


# ---------------------------------------------------------------------------
# quick — small corpus and error paths
# ---------------------------------------------------------------------------


def test_quick_corpus_too_small(runner: CliRunner, tmp_path: Path) -> None:
    """quick rejects corpus with <= 10 items (k=10 requires > 10)."""
    rng = np.random.default_rng(5)
    pa = str(tmp_path / "a.npy")
    pb = str(tmp_path / "b.npy")
    np.save(pa, rng.standard_normal((5, 4)))
    np.save(pb, rng.standard_normal((5, 4)))
    result = runner.invoke(main, ["quick", pa, pb])
    assert result.exit_code == 2


def test_quick_value_error_exits_2(
    runner: CliRunner, npy_pair: tuple[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """ValueError in quick maps to exit code 2."""
    import edm.cli as cli_mod

    def _raise_ve(*_: object) -> None:
        raise ValueError("bad")

    monkeypatch.setattr(cli_mod, "validate_embedding_pair", _raise_ve)
    pa, pb = npy_pair
    result = runner.invoke(main, ["quick", pa, pb])
    assert result.exit_code == 2
