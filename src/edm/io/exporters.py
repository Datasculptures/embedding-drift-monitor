"""Report formatters: text and JSON output for EDM drift reports."""

from edm.metrics.neighborhood import NeighborhoodMetrics

_SEPARATOR = "=" * 60
_DIVIDER = "-" * 60

# Phase 1 lightweight severity bands (replaced by full module in Phase 2)
_JACCARD_BANDS = [(0.8, "LOW DRIFT"), (0.5, "MODERATE DRIFT"), (0.0, "HIGH DRIFT")]
_RANK_BANDS = [(0.85, "LOW DRIFT"), (0.6, "MODERATE DRIFT"), (0.0, "HIGH DRIFT")]


def _band(value: float, bands: list[tuple[float, str]]) -> str:
    """Return the severity label for a metric value using a band table.

    Args:
        value: The metric value.
        bands: List of (threshold, label) pairs in descending threshold order.
            The first band whose threshold <= value is returned.

    Returns:
        The matching severity label string.
    """
    for threshold, label in bands:
        if value >= threshold:
            return label
    return bands[-1][1]


def _jaccard_band(value: float) -> str:
    """Return the drift severity label for a Jaccard mean value."""
    return _band(value, _JACCARD_BANDS)


def _rank_band(value: float) -> str:
    """Return the drift severity label for a rank correlation mean value."""
    return _band(value, _RANK_BANDS)


def _interpretation(metrics_k10: NeighborhoodMetrics) -> str:
    """Generate a brief interpretation paragraph from k=10 metrics.

    Args:
        metrics_k10: NeighborhoodMetrics at k=10.

    Returns:
        A concise multi-sentence interpretation string.
    """
    j = metrics_k10.jaccard_mean
    r = metrics_k10.rank_correlation_mean
    lost_pct = round((1.0 - j) * 100)

    j_label = _jaccard_band(j)
    r_label = _rank_band(r) if r == r else "UNDEFINED"  # NaN check: NaN != NaN

    if j_label == "LOW DRIFT" and r_label == "LOW DRIFT":
        return (
            "Embedding spaces are highly similar. Drift is minimal. "
            "Safe to deploy the candidate model without structural concerns."
        )

    if j_label in ("LOW DRIFT", "MODERATE DRIFT") and r_label == "LOW DRIFT":
        return (
            f"Neighbourhood membership shifts somewhat "
            f"(approximately {lost_pct}% of close neighbours at k=10 changed), "
            f"but rank ordering is well preserved. "
            f"Likely safe for ranking-based applications."
        )

    if j_label == "MODERATE DRIFT":
        return (
            f"Neighbourhood structure shows moderate drift. "
            f"Approximately {lost_pct}% of close neighbours (k=10) are no longer "
            f"present in the candidate space. "
            f"Review affected regions before deployment."
        )

    return (
        f"Neighbourhood structure shows substantial drift. "
        f"Approximately {lost_pct}% of close neighbours (k=10) have changed. "
        f"Manual review strongly recommended before deployment."
    )


def format_text_report(
    results: dict[int, NeighborhoodMetrics],
    embeddings_a_path: str,
    embeddings_b_path: str,
    n_items: int,
    dim_a: int,
    dim_b: int,
    warnings: list[str],
) -> str:
    """Format neighbourhood metric results as a human-readable text report.

    Args:
        results: Dictionary mapping k values to NeighborhoodMetrics.
        embeddings_a_path: Display path for the reference embedding file.
        embeddings_b_path: Display path for the candidate embedding file.
        n_items: Number of items in the corpus.
        dim_a: Dimensionality of the reference embeddings.
        dim_b: Dimensionality of the candidate embeddings.
        warnings: Validation warnings to include in the report.

    Returns:
        A formatted text report as a string.
    """
    lines: list[str] = []
    a = lines.append

    a(_SEPARATOR)
    a("  Embedding Drift Monitor — Phase 1 Report")
    a(_SEPARATOR)
    a("")
    a(f"Reference: {embeddings_a_path}")
    a(f"Candidate: {embeddings_b_path}")
    a("")
    a(f"Corpus size:    {n_items:,} items")
    a(f"Dimensions:     A={dim_a}, B={dim_b}")
    a("")
    a("Warnings:")
    if warnings:
        for w in warnings:
            a(f"  {w}")
    else:
        a("  (none)")
    a("")

    # Neighbourhood Jaccard section
    a(_DIVIDER)
    a("  Neighbourhood Stability (Jaccard)")
    a(_DIVIDER)
    a("")
    for k in sorted(results):
        m = results[k]
        label = _jaccard_band(m.jaccard_mean)
        a(f"  k={k:3d}  |  mean = {m.jaccard_mean:.4f}   [{label}]")
    a("")

    # Rank correlation section
    a(_DIVIDER)
    a("  Neighbourhood Rank Correlation (Spearman)")
    a(_DIVIDER)
    a("")
    for k in sorted(results):
        m = results[k]
        if m.rank_correlation_mean != m.rank_correlation_mean:  # NaN check
            a(f"  k={k:3d}  |  mean = UNDEFINED")
        else:
            label = _rank_band(m.rank_correlation_mean)
            a(f"  k={k:3d}  |  mean = {m.rank_correlation_mean:.4f}   [{label}]")
    a("")

    # Interpretation
    a(_DIVIDER)
    a("  Interpretation")
    a(_DIVIDER)
    a("")
    if 10 in results:
        interp = _interpretation(results[10])
    else:
        # Fall back to the smallest available k
        k_ref = sorted(results)[0]
        interp = _interpretation(results[k_ref])

    # Wrap at ~60 chars
    import textwrap

    for para in textwrap.wrap(interp, width=60):
        a(para)
    a("")
    a(
        "Phase 1 reports neighbourhood metrics only. For complete"
    )
    a(
        "drift assessment including distribution shift, cluster"
    )
    a(
        "stability, and global geometry, run Phase 2+."
    )
    a("")
    a(_SEPARATOR)

    return "\n".join(lines)
