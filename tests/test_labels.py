"""Tests for edm.io.labels."""

import json
from pathlib import Path

import numpy as np
import pytest

from edm.io.labels import build_label_data, load_labels, load_metadata

# ---------------------------------------------------------------------------
# load_labels — happy path
# ---------------------------------------------------------------------------


def test_load_labels_basic(tmp_path: Path) -> None:
    """Load 100 labels from a simple text file."""
    f = tmp_path / "labels.txt"
    f.write_text("\n".join(f"label_{i}" for i in range(100)), encoding="utf-8")
    result = load_labels(f, expected_n=100)
    assert result.shape == (100,)
    assert result[0] == "label_0"
    assert result[99] == "label_99"


def test_load_labels_trailing_newline(tmp_path: Path) -> None:
    """Trailing newline at end of file is stripped — still 100 labels."""
    f = tmp_path / "labels.txt"
    content = "\n".join(f"label_{i}" for i in range(100)) + "\n"
    f.write_text(content, encoding="utf-8")
    result = load_labels(f, expected_n=100)
    assert len(result) == 100


def test_load_labels_unicode(tmp_path: Path) -> None:
    """Unicode labels are accepted and preserved."""
    f = tmp_path / "labels.txt"
    labels = ["café", "naïve", "日本語", "Ω"]
    f.write_text("\n".join(labels), encoding="utf-8")
    result = load_labels(f, expected_n=4)
    assert list(result) == labels


def test_load_labels_strips_whitespace(tmp_path: Path) -> None:
    """Whitespace is stripped from each label."""
    f = tmp_path / "labels.txt"
    f.write_text("  foo  \n  bar  \n", encoding="utf-8")
    result = load_labels(f, expected_n=2)
    assert result[0] == "foo"
    assert result[1] == "bar"


def test_load_labels_dtype_object(tmp_path: Path) -> None:
    """Returned array has object dtype (strings)."""
    f = tmp_path / "labels.txt"
    f.write_text("a\nb\n", encoding="utf-8")
    result = load_labels(f, expected_n=2)
    assert result.dtype == object


# ---------------------------------------------------------------------------
# load_labels — error cases
# ---------------------------------------------------------------------------


def test_load_labels_missing_file(tmp_path: Path) -> None:
    """Missing file raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_labels(tmp_path / "nonexistent.txt", expected_n=10)


def test_load_labels_blank_line_middle_raises(tmp_path: Path) -> None:
    """A blank line in the middle of the file raises ValueError."""
    f = tmp_path / "labels.txt"
    f.write_text("a\n\nb\n", encoding="utf-8")
    with pytest.raises(ValueError, match="blank line"):
        load_labels(f, expected_n=3)


def test_load_labels_empty_file_raises(tmp_path: Path) -> None:
    """An empty labels file raises ValueError."""
    f = tmp_path / "labels.txt"
    f.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        load_labels(f, expected_n=0)


def test_load_labels_wrong_count_raises(tmp_path: Path) -> None:
    """Wrong label count raises ValueError with both counts."""
    f = tmp_path / "labels.txt"
    f.write_text("a\nb\nc\n", encoding="utf-8")
    with pytest.raises(ValueError, match="3"):
        load_labels(f, expected_n=10)


def test_load_labels_wrong_count_mentions_expected(tmp_path: Path) -> None:
    """ValueError for wrong count mentions the expected count."""
    f = tmp_path / "labels.txt"
    f.write_text("a\nb\n", encoding="utf-8")
    with pytest.raises(ValueError, match="10"):
        load_labels(f, expected_n=10)


def test_load_labels_file_too_large_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Labels file exceeding 10 MB cap raises ValueError."""
    import edm.io.labels as mod

    f = tmp_path / "labels.txt"
    f.write_text("a\n", encoding="utf-8")
    monkeypatch.setattr(mod, "_MAX_LABEL_FILE_BYTES", 0)
    with pytest.raises(ValueError, match="MB cap"):
        load_labels(f, expected_n=1)


# ---------------------------------------------------------------------------
# load_metadata — CSV
# ---------------------------------------------------------------------------


def test_load_metadata_csv_basic(tmp_path: Path) -> None:
    """Load a simple CSV metadata file."""
    f = tmp_path / "meta.csv"
    f.write_text("category,score\nA,1.0\nB,2.0\nC,3.0\n", encoding="utf-8")
    result = load_metadata(f, expected_n=3)
    assert "category" in result
    assert "score" in result
    assert result["score"].dtype == np.float64
    np.testing.assert_array_equal(result["score"], [1.0, 2.0, 3.0])


def test_load_metadata_csv_string_column(tmp_path: Path) -> None:
    """Non-numeric CSV columns are kept as object arrays."""
    f = tmp_path / "meta.csv"
    f.write_text("tag\nfoo\nbar\nbaz\n", encoding="utf-8")
    result = load_metadata(f, expected_n=3)
    assert result["tag"].dtype == object
    assert list(result["tag"]) == ["foo", "bar", "baz"]


def test_load_metadata_csv_wrong_row_count_raises(tmp_path: Path) -> None:
    """CSV with wrong row count raises ValueError."""
    f = tmp_path / "meta.csv"
    f.write_text("a\n1\n2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="2"):
        load_metadata(f, expected_n=5)


# ---------------------------------------------------------------------------
# load_metadata — JSON
# ---------------------------------------------------------------------------


def test_load_metadata_json_basic(tmp_path: Path) -> None:
    """Load a JSON array-of-objects metadata file."""
    f = tmp_path / "meta.json"
    data = [{"cat": "A", "score": 1.0}, {"cat": "B", "score": 2.0}]
    f.write_text(json.dumps(data), encoding="utf-8")
    result = load_metadata(f, expected_n=2)
    assert "cat" in result
    assert "score" in result
    np.testing.assert_array_equal(result["score"], [1.0, 2.0])


def test_load_metadata_json_wrong_row_count_raises(tmp_path: Path) -> None:
    """JSON with wrong item count raises ValueError."""
    f = tmp_path / "meta.json"
    f.write_text(json.dumps([{"x": 1}]), encoding="utf-8")
    with pytest.raises(ValueError, match="1"):
        load_metadata(f, expected_n=5)


def test_load_metadata_json_not_array_raises(tmp_path: Path) -> None:
    """JSON that is not a top-level array raises ValueError."""
    f = tmp_path / "meta.json"
    f.write_text('{"key": "value"}', encoding="utf-8")
    with pytest.raises(ValueError, match="array"):
        load_metadata(f, expected_n=1)


# ---------------------------------------------------------------------------
# load_metadata — format error
# ---------------------------------------------------------------------------


def test_load_metadata_unsupported_format_raises(tmp_path: Path) -> None:
    """Unsupported file extension raises ValueError."""
    f = tmp_path / "meta.xml"
    f.write_text("<data/>", encoding="utf-8")
    with pytest.raises(ValueError, match=".xml"):
        load_metadata(f, expected_n=1)


def test_load_metadata_missing_file_raises(tmp_path: Path) -> None:
    """Missing metadata file raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_metadata(tmp_path / "nonexistent.csv", expected_n=5)


# ---------------------------------------------------------------------------
# build_label_data
# ---------------------------------------------------------------------------


def test_build_label_data_counts(tmp_path: Path) -> None:
    """build_label_data correctly counts unique labels."""
    labels = np.array(["A", "B", "A", "C", "B", "A"], dtype=object)
    ld = build_label_data(labels)
    assert ld.label_counts["A"] == 3
    assert ld.label_counts["B"] == 2
    assert ld.label_counts["C"] == 1


def test_build_label_data_unique_labels_sorted(tmp_path: Path) -> None:
    """unique_labels are sorted alphabetically."""
    labels = np.array(["Z", "A", "M"], dtype=object)
    ld = build_label_data(labels)
    assert ld.unique_labels == ["A", "M", "Z"]


def test_build_label_data_no_metadata(tmp_path: Path) -> None:
    """metadata is None when not provided."""
    labels = np.array(["A", "B"], dtype=object)
    ld = build_label_data(labels)
    assert ld.metadata is None


def test_build_label_data_with_metadata(tmp_path: Path) -> None:
    """Metadata is stored when provided."""
    labels = np.array(["A", "B"], dtype=object)
    meta = {"score": np.array([1.0, 2.0])}
    ld = build_label_data(labels, metadata=meta)
    assert ld.metadata is not None
    assert "score" in ld.metadata


def test_label_data_is_frozen() -> None:
    """LabelData is a frozen dataclass."""
    from dataclasses import FrozenInstanceError

    labels = np.array(["A", "B"], dtype=object)
    ld = build_label_data(labels)
    with pytest.raises(FrozenInstanceError):
        ld.unique_labels = []  # type: ignore[misc]
