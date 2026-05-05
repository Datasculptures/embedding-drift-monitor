"""Embedding matrix loaders for .npy, .npz, .csv, and .tsv formats."""

from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

MAX_EMBEDDING_FILE_BYTES = 50 * 1024 * 1024  # 50 MB
MAX_TEXT_FILE_BYTES = 10 * 1024 * 1024  # 10 MB

_SUPPORTED_EXTENSIONS = (".npy", ".npz", ".csv", ".tsv")


def get_supported_formats() -> list[str]:
    """Return the list of supported file extensions.

    Returns:
        List of lowercase file extension strings including the dot.
    """
    return list(_SUPPORTED_EXTENSIONS)


def load_embeddings(path: Path | str) -> npt.NDArray[Any]:
    """Load an embedding matrix from a supported file format.

    Supported formats: .npy, .npz, .csv, .tsv

    EDM does not support pickled NumPy files. This is intentional —
    pickled files can execute arbitrary code on load.

    Args:
        path: Path to the embedding file.

    Returns:
        A 2D numpy array of shape (n_items, embedding_dim).

    Raises:
        FileNotFoundError: If the path does not exist.
        ValueError: If the file format is unsupported, the data is not 2D,
            or the array is empty.
    """
    p = Path(path)

    if not p.exists():
        raise FileNotFoundError(f"Embedding file not found: {p.name}")

    if not p.is_file():
        raise ValueError(f"Path is not a file: {p.name}")

    ext = p.suffix.lower()
    if ext not in _SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported format '{ext}' for {p.name}. "
            f"Supported: {', '.join(_SUPPORTED_EXTENSIONS)}"
        )

    is_text = ext in (".csv", ".tsv")
    max_bytes = MAX_TEXT_FILE_BYTES if is_text else MAX_EMBEDDING_FILE_BYTES
    _check_file_size(p, max_bytes)

    if ext == ".npy":
        arr = _load_npy(p)
    elif ext == ".npz":
        arr = _load_npz(p)
    elif ext == ".csv":
        arr = _load_delimited(p, delimiter=",")
    else:
        arr = _load_delimited(p, delimiter="\t")

    return _validate_array(arr, p.name)


def _check_file_size(path: Path, max_bytes: int) -> None:
    """Reject files exceeding the size cap.

    Args:
        path: The file path to check.
        max_bytes: Maximum allowed file size in bytes.

    Raises:
        ValueError: If the file exceeds the cap.
    """
    size = path.stat().st_size
    if size > max_bytes:
        raise ValueError(
            f"File {path.name} is {size / 1_000_000:.1f} MB, "
            f"exceeding the {max_bytes // (1024 * 1024)} MB cap."
        )


def _load_npy(path: Path) -> npt.NDArray[Any]:
    """Load a .npy file.

    Args:
        path: Path to the .npy file.

    Returns:
        The loaded numpy array.
    """
    return np.load(path, allow_pickle=False)  # type: ignore[no-any-return]


def _load_npz(path: Path) -> npt.NDArray[Any]:
    """Load a .npz archive containing exactly one array.

    Args:
        path: Path to the .npz file.

    Returns:
        The single array from the archive.

    Raises:
        ValueError: If the archive contains zero or multiple arrays.
    """
    archive = np.load(path, allow_pickle=False)
    keys = list(archive.keys())
    if len(keys) == 0:
        raise ValueError(f"NPZ archive {path.name} contains no arrays.")
    if len(keys) > 1:
        raise ValueError(
            f"NPZ archive {path.name} contains multiple arrays: {keys}. "
            f"Extract the desired array first (e.g. np.load(path)['{keys[0]}'])."
        )
    return archive[keys[0]]  # type: ignore[no-any-return]


def _load_delimited(path: Path, delimiter: str) -> npt.NDArray[Any]:
    """Load a CSV or TSV file into a float array.

    Attempts to parse the first row as floats. If that fails, treats it as
    a header and skips it.

    Args:
        path: Path to the delimited file.
        delimiter: Column delimiter character.

    Returns:
        A 2D float array.

    Raises:
        ValueError: If the file cannot be parsed as numeric data.
    """
    try:
        return np.loadtxt(
            path,
            delimiter=delimiter,
            encoding="utf-8",
            dtype=np.float64,
        )
    except ValueError:
        # First row is likely a header — skip and retry
        return np.loadtxt(
            path,
            delimiter=delimiter,
            encoding="utf-8",
            dtype=np.float64,
            skiprows=1,
        )


def _validate_array(arr: npt.NDArray[Any], name: str) -> npt.NDArray[Any]:
    """Validate array shape and dtype after loading.

    Args:
        arr: The loaded array.
        name: Filename for error messages.

    Returns:
        The validated (and dtype-coerced) array.

    Raises:
        ValueError: If the array is not 2D, is empty, or has wrong dtype.
    """
    if arr.ndim != 2:
        hint = " Consider reshaping with .reshape(-1, 1)." if arr.ndim == 1 else ""
        raise ValueError(
            f"Embedding array in {name} must be 2D, got {arr.ndim}D.{hint}"
        )

    if arr.size == 0:
        raise ValueError(f"Embedding array in {name} is empty.")

    if arr.dtype.kind not in ("f", "i", "u"):
        raise ValueError(
            f"Embedding array in {name} has unsupported dtype '{arr.dtype}'. "
            f"Expected numeric (float, int) data."
        )

    if arr.dtype.kind != "f":
        arr = arr.astype(np.float64)

    return arr
