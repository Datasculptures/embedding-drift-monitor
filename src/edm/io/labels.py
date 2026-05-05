"""Label and metadata loading for EDM corpora."""

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

_MAX_LABEL_FILE_BYTES = 10 * 1024 * 1024  # 10 MB — text file standard cap


@dataclass(frozen=True)
class LabelData:
    """Labels and optional metadata for corpus items.

    Attributes:
        labels: Array of shape (n_items,) with string labels (dtype=object).
            Each label identifies which group/category/region the item belongs to.
        unique_labels: Sorted list of unique label values.
        label_counts: Dictionary mapping each label to its count.
        metadata: Optional dictionary mapping column names to arrays of per-item
            values. None if no metadata file was provided.
    """

    labels: npt.NDArray[Any]
    unique_labels: list[str]
    label_counts: dict[str, int]
    metadata: dict[str, npt.NDArray[Any]] | None


def load_labels(
    path: Path | str,
    expected_n: int,
) -> npt.NDArray[Any]:
    """Load a labels file (one label per line).

    Args:
        path: Path to the labels file. Must be a UTF-8 text file with one label
            per line. Blank lines are not permitted — they indicate a missing label.
        expected_n: Expected number of labels. Must match the number of rows in
            the embedding matrices.

    Returns:
        Array of shape (n_items,) with object (string) dtype.

    Raises:
        FileNotFoundError: If the path does not exist.
        ValueError: If the file is empty, contains a blank line, or the label
            count does not match expected_n.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Labels file not found: {p.name}")

    if p.stat().st_size > _MAX_LABEL_FILE_BYTES:
        size_mb = p.stat().st_size / (1024 * 1024)
        raise ValueError(
            f"Labels file '{p.name}' exceeds the 10 MB cap ({size_mb:.1f} MB)."
        )

    with open(p, encoding="utf-8", errors="strict") as f:
        raw = f.read()

    lines = raw.splitlines()

    # Trim trailing blank lines produced by a final newline.
    while lines and lines[-1].strip() == "":
        lines.pop()

    if not lines:
        raise ValueError(f"Labels file '{p.name}' is empty.")

    for i, line in enumerate(lines):
        if line.strip() == "":
            raise ValueError(
                f"Labels file '{p.name}' has a blank line at position {i + 1}."
            )

    labels_list = [line.strip() for line in lines]

    if len(labels_list) != expected_n:
        raise ValueError(
            f"Labels file '{p.name}' has {len(labels_list)} labels "
            f"but embedding matrices have {expected_n} rows."
        )

    return np.array(labels_list, dtype=object)


def load_metadata(
    path: Path | str,
    expected_n: int,
) -> dict[str, npt.NDArray[Any]]:
    """Load a metadata file (CSV or JSON).

    CSV format: first row is a header; subsequent rows are per-item values.
    JSON format: top-level array of objects, one per item.

    Numeric columns are coerced to float64; columns that cannot be parsed as
    floats are kept as object (string) arrays.

    Args:
        path: Path to the metadata file. Extension must be .csv or .json.
        expected_n: Expected number of rows/items.

    Returns:
        Dictionary mapping column/key names to per-item arrays.

    Raises:
        FileNotFoundError: If the path does not exist.
        ValueError: If the row count does not match expected_n, if the file is
            empty (CSV), or if the format is unsupported.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Metadata file not found: {p.name}")

    if p.stat().st_size > _MAX_LABEL_FILE_BYTES:
        size_mb = p.stat().st_size / (1024 * 1024)
        raise ValueError(
            f"Metadata file '{p.name}' exceeds the 10 MB cap ({size_mb:.1f} MB)."
        )

    suffix = p.suffix.lower()
    if suffix == ".csv":
        return _load_metadata_csv(p, expected_n)
    elif suffix == ".json":
        return _load_metadata_json(p, expected_n)
    else:
        raise ValueError(
            f"Unsupported metadata format '{suffix}'. Use .csv or .json."
        )


def _load_metadata_csv(p: Path, expected_n: int) -> dict[str, npt.NDArray[Any]]:
    """Load metadata from a CSV file with a header row."""
    with open(p, encoding="utf-8", errors="strict") as f:
        reader = csv.reader(f)
        rows = list(reader)

    if len(rows) < 1:
        raise ValueError(
            f"CSV metadata file '{p.name}' is empty."
        )

    headers = rows[0]
    data_rows = rows[1:]

    if len(data_rows) != expected_n:
        raise ValueError(
            f"Metadata file '{p.name}' has {len(data_rows)} data rows "
            f"but embedding matrices have {expected_n} rows."
        )

    result: dict[str, npt.NDArray[Any]] = {}
    for col_idx, col_name in enumerate(headers):
        col_values = [
            row[col_idx] if col_idx < len(row) else "" for row in data_rows
        ]
        try:
            result[col_name] = np.array(
                [float(v) for v in col_values], dtype=np.float64
            )
        except ValueError:
            result[col_name] = np.array(col_values, dtype=object)

    return result


def _load_metadata_json(p: Path, expected_n: int) -> dict[str, npt.NDArray[Any]]:
    """Load metadata from a JSON array of objects."""
    with open(p, encoding="utf-8", errors="strict") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError(
            f"JSON metadata file '{p.name}' must contain a top-level array."
        )

    if len(data) != expected_n:
        raise ValueError(
            f"Metadata file '{p.name}' has {len(data)} items "
            f"but embedding matrices have {expected_n} rows."
        )

    if not data:
        return {}

    keys: list[str] = []
    for obj in data:
        if isinstance(obj, dict):
            for k in obj:
                if k not in keys:
                    keys.append(k)

    result: dict[str, npt.NDArray[Any]] = {}
    for key in keys:
        col_values: list[object] = [
            obj.get(key, "") if isinstance(obj, dict) else "" for obj in data
        ]
        try:
            result[key] = np.array(
                [float(v) for v in col_values], dtype=np.float64  # type: ignore[arg-type]
            )
        except (ValueError, TypeError):
            result[key] = np.array(col_values, dtype=object)

    return result


def build_label_data(
    labels: npt.NDArray[Any],
    metadata: dict[str, npt.NDArray[Any]] | None = None,
) -> LabelData:
    """Construct a LabelData from labels and optional metadata.

    Args:
        labels: Array of shape (n_items,) with string labels.
        metadata: Optional dict mapping column names to per-item arrays.

    Returns:
        A frozen LabelData with unique_labels and label_counts computed.
    """
    unique_labels = sorted({str(lbl) for lbl in labels.tolist()})
    label_counts = {lbl: int(np.sum(labels == lbl)) for lbl in unique_labels}
    return LabelData(
        labels=labels,
        unique_labels=unique_labels,
        label_counts=label_counts,
        metadata=metadata,
    )
