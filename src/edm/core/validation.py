"""Input validation and shape checking for embedding matrix pairs."""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt


class ShapeMismatchError(ValueError):
    """Raised when two embedding matrices have different row counts."""


class DegenerateInputError(ValueError):
    """Raised when an embedding matrix is degenerate (empty, all-NaN, etc.)."""


@dataclass
class ValidationReport:
    """Result of validating a pair of embedding matrices.

    Attributes:
        n_items: Number of rows (corpus size), shared between both matrices.
        dim_a: Dimensionality of the reference embeddings.
        dim_b: Dimensionality of the candidate embeddings.
        nan_count_a: Number of NaN values in matrix A.
        nan_count_b: Number of NaN values in matrix B.
        inf_count_a: Number of Inf values in matrix A.
        inf_count_b: Number of Inf values in matrix B.
        warnings: Non-fatal diagnostic messages.
    """

    n_items: int
    dim_a: int
    dim_b: int
    nan_count_a: int
    nan_count_b: int
    inf_count_a: int
    inf_count_b: int
    warnings: list[str] = field(default_factory=list)


def validate_embedding_pair(
    embeddings_a: npt.NDArray[Any],
    embeddings_b: npt.NDArray[Any],
) -> ValidationReport:
    """Validate two embedding matrices for comparability.

    Checks that both arrays are 2D and share the same number of rows.
    Differing dimensionalities between A and B are valid. NaN/Inf values
    are reported as warnings but do not cause failure — Phase 2 will offer
    an option to exclude affected rows.

    Args:
        embeddings_a: Reference embedding matrix.
        embeddings_b: Candidate embedding matrix.

    Returns:
        A ValidationReport with counts and any non-fatal warnings.

    Raises:
        ValueError: If either array is not 2D or is empty.
        ShapeMismatchError: If the arrays have different row counts.
    """
    _assert_2d_nonempty(embeddings_a, label="A")
    _assert_2d_nonempty(embeddings_b, label="B")

    n_a, dim_a = embeddings_a.shape
    n_b, dim_b = embeddings_b.shape

    if n_a != n_b:
        raise ShapeMismatchError(
            f"Row count mismatch: A has {n_a} rows, B has {n_b} rows. "
            f"Both matrices must represent the same corpus."
        )

    warnings: list[str] = []

    nan_count_a = int(np.isnan(embeddings_a).sum())
    nan_count_b = int(np.isnan(embeddings_b).sum())
    inf_count_a = int(np.isinf(embeddings_a).sum())
    inf_count_b = int(np.isinf(embeddings_b).sum())

    if nan_count_a > 0:
        warnings.append(
            f"Matrix A contains {nan_count_a} NaN value(s). "
            f"Metric results may be unreliable."
        )
    if nan_count_b > 0:
        warnings.append(
            f"Matrix B contains {nan_count_b} NaN value(s). "
            f"Metric results may be unreliable."
        )
    if inf_count_a > 0:
        warnings.append(
            f"Matrix A contains {inf_count_a} Inf value(s). "
            f"Metric results may be unreliable."
        )
    if inf_count_b > 0:
        warnings.append(
            f"Matrix B contains {inf_count_b} Inf value(s). "
            f"Metric results may be unreliable."
        )

    if dim_a != dim_b:
        warnings.append(
            f"Dimensionality differs: A={dim_a}d, B={dim_b}d. "
            f"This is expected when comparing embeddings from different models."
        )

    return ValidationReport(
        n_items=n_a,
        dim_a=dim_a,
        dim_b=dim_b,
        nan_count_a=nan_count_a,
        nan_count_b=nan_count_b,
        inf_count_a=inf_count_a,
        inf_count_b=inf_count_b,
        warnings=warnings,
    )


def _assert_2d_nonempty(arr: npt.NDArray[Any], label: str) -> None:
    """Assert that an array is 2D and non-empty.

    Args:
        arr: The array to check.
        label: Short label used in error messages (e.g. "A" or "B").

    Raises:
        ValueError: If the array is not 2D or has zero size.
    """
    if arr.ndim != 2:
        raise ValueError(
            f"Embedding matrix {label} must be 2D, got {arr.ndim}D."
        )
    if arr.size == 0:
        raise ValueError(f"Embedding matrix {label} is empty.")
