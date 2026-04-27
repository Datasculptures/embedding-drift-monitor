"""Tests for edm.io.loaders."""

import io
import pickle

import numpy as np
import pytest

from edm.io.loaders import (
    MAX_EMBEDDING_FILE_BYTES,
    MAX_TEXT_FILE_BYTES,
    get_supported_formats,
    load_embeddings,
)


@pytest.fixture
def small_array() -> np.ndarray:
    """Small deterministic 2D float64 array for tests."""
    rng = np.random.default_rng(0)
    return rng.standard_normal((20, 8)).astype(np.float64)


# ---------------------------------------------------------------------------
# .npy
# ---------------------------------------------------------------------------


def test_load_npy(tmp_path: pytest.TempPathFactory, small_array: np.ndarray) -> None:
    """Load a valid .npy file and verify shape and dtype."""
    p = tmp_path / "emb.npy"  # type: ignore[operator]
    np.save(p, small_array)
    result = load_embeddings(p)
    assert result.shape == small_array.shape
    assert result.dtype.kind == "f"


def test_load_npy_integer_coerced(tmp_path: pytest.TempPathFactory) -> None:
    """Integer .npy arrays are coerced to float64."""
    arr = np.arange(40, dtype=np.int32).reshape(5, 8)
    p = tmp_path / "int.npy"  # type: ignore[operator]
    np.save(p, arr)
    result = load_embeddings(p)
    assert result.dtype.kind == "f"


def test_load_npy_rejects_1d(tmp_path: pytest.TempPathFactory) -> None:
    """A 1D .npy file raises ValueError."""
    p = tmp_path / "flat.npy"  # type: ignore[operator]
    np.save(p, np.zeros(10))
    with pytest.raises(ValueError, match="2D"):
        load_embeddings(p)


def test_load_npy_rejects_empty(tmp_path: pytest.TempPathFactory) -> None:
    """An empty .npy file raises ValueError."""
    p = tmp_path / "empty.npy"  # type: ignore[operator]
    np.save(p, np.zeros((0, 8)))
    with pytest.raises(ValueError, match="empty"):
        load_embeddings(p)


def test_load_npy_rejects_pickle(tmp_path: pytest.TempPathFactory) -> None:
    """A pickled .npy file is rejected (allow_pickle=False enforced)."""
    p = tmp_path / "pickled.npy"  # type: ignore[operator]
    obj = {"not": "an array"}
    buf = io.BytesIO()
    np.save(buf, obj, allow_pickle=True)  # type: ignore[call-overload]
    p.write_bytes(buf.getvalue())
    with pytest.raises(Exception):
        load_embeddings(p)


# ---------------------------------------------------------------------------
# .npz
# ---------------------------------------------------------------------------


def test_load_npz_single_array(
    tmp_path: pytest.TempPathFactory, small_array: np.ndarray
) -> None:
    """Load a .npz archive with one array."""
    p = tmp_path / "emb.npz"  # type: ignore[operator]
    np.savez(p, arr=small_array)
    result = load_embeddings(p)
    assert result.shape == small_array.shape


def test_load_npz_multiple_arrays_raises(
    tmp_path: pytest.TempPathFactory, small_array: np.ndarray
) -> None:
    """A .npz archive with multiple arrays raises ValueError listing keys."""
    p = tmp_path / "multi.npz"  # type: ignore[operator]
    np.savez(p, a=small_array, b=small_array)
    with pytest.raises(ValueError, match="multiple arrays"):
        load_embeddings(p)


# ---------------------------------------------------------------------------
# .csv / .tsv
# ---------------------------------------------------------------------------


def test_load_csv_no_header(
    tmp_path: pytest.TempPathFactory, small_array: np.ndarray
) -> None:
    """Load a CSV file without a header row."""
    p = tmp_path / "emb.csv"  # type: ignore[operator]
    np.savetxt(p, small_array, delimiter=",", encoding="utf-8")
    result = load_embeddings(p)
    assert result.shape == small_array.shape
    np.testing.assert_allclose(result, small_array, rtol=1e-5)


def test_load_csv_with_header(
    tmp_path: pytest.TempPathFactory, small_array: np.ndarray
) -> None:
    """Load a CSV file whose first row contains non-numeric header strings."""
    p = tmp_path / "header.csv"  # type: ignore[operator]
    header = ",".join(f"dim{i}" for i in range(small_array.shape[1]))
    with open(p, "w", encoding="utf-8") as f:
        f.write(header + "\n")
        np.savetxt(f, small_array, delimiter=",")
    result = load_embeddings(p)
    assert result.shape == small_array.shape


def test_load_tsv(
    tmp_path: pytest.TempPathFactory, small_array: np.ndarray
) -> None:
    """Load a TSV file."""
    p = tmp_path / "emb.tsv"  # type: ignore[operator]
    np.savetxt(p, small_array, delimiter="\t", encoding="utf-8")
    result = load_embeddings(p)
    assert result.shape == small_array.shape


# ---------------------------------------------------------------------------
# Format / path errors
# ---------------------------------------------------------------------------


def test_rejects_unsupported_extension(tmp_path: pytest.TempPathFactory) -> None:
    """An unsupported file extension raises ValueError listing supported formats."""
    p = tmp_path / "emb.txt"  # type: ignore[operator]
    p.write_text("1.0 2.0\n3.0 4.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported format"):
        load_embeddings(p)


def test_rejects_missing_file() -> None:
    """A non-existent path raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_embeddings("/nonexistent/path/emb.npy")


def test_get_supported_formats() -> None:
    """get_supported_formats returns the expected extensions."""
    fmts = get_supported_formats()
    assert ".npy" in fmts
    assert ".npz" in fmts
    assert ".csv" in fmts
    assert ".tsv" in fmts


# ---------------------------------------------------------------------------
# File size cap
# ---------------------------------------------------------------------------


def test_embedding_file_size_cap_exceeded(
    tmp_path: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A .npy file exceeding 50 MB is rejected."""
    import edm.io.loaders as loaders_mod

    p = tmp_path / "big.npy"  # type: ignore[operator]
    np.save(p, np.zeros((10, 10)))

    def _fake_check(path: object, max_bytes: int) -> None:
        raise ValueError(f"File big.npy is 51.0 MB, exceeding the {max_bytes // (1024 * 1024)} MB cap.")

    monkeypatch.setattr(loaders_mod, "_check_file_size", _fake_check)
    with pytest.raises(ValueError, match="MB cap"):
        load_embeddings(p)


def test_text_file_size_cap_exceeded(
    tmp_path: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A .csv file exceeding 10 MB is rejected."""
    import edm.io.loaders as loaders_mod

    p = tmp_path / "big.csv"  # type: ignore[operator]
    np.savetxt(p, np.zeros((5, 5)), delimiter=",", encoding="utf-8")

    def _fake_check(path: object, max_bytes: int) -> None:
        raise ValueError(f"File big.csv is 11.0 MB, exceeding the {max_bytes // (1024 * 1024)} MB cap.")

    monkeypatch.setattr(loaders_mod, "_check_file_size", _fake_check)
    with pytest.raises(ValueError, match="MB cap"):
        load_embeddings(p)


def test_check_file_size_at_cap_accepted(tmp_path: pytest.TempPathFactory, small_array: np.ndarray) -> None:
    """_check_file_size does not raise when size equals the cap exactly."""
    from edm.io.loaders import _check_file_size, MAX_EMBEDDING_FILE_BYTES

    p = tmp_path / "exact.npy"  # type: ignore[operator]
    np.save(p, small_array)
    # Override real stat with a known size via monkeypatching is fragile;
    # instead test the function logic directly with a fake path object.
    import os

    class _FakePath:
        name = "exact.npy"

        def stat(self) -> os.stat_result:  # type: ignore[override]
            r = os.stat_result((0,) * 10)
            object.__setattr__(r, "st_size", MAX_EMBEDDING_FILE_BYTES)
            return r

    # _check_file_size only calls path.stat().st_size
    # We verify it raises when over and passes when equal
    class _AtCap:
        name = "exact.npy"
        class _S:
            st_size = MAX_EMBEDDING_FILE_BYTES
        def stat(self) -> "_AtCap._S":
            return self._S()

    class _OverCap:
        name = "exact.npy"
        class _S:
            st_size = MAX_EMBEDDING_FILE_BYTES + 1
        def stat(self) -> "_OverCap._S":
            return self._S()

    _check_file_size(_AtCap(), MAX_EMBEDDING_FILE_BYTES)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="MB cap"):
        _check_file_size(_OverCap(), MAX_EMBEDDING_FILE_BYTES)  # type: ignore[arg-type]
