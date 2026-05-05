"""Default severity thresholds and TOML-overridable threshold configuration."""

import tomllib
from pathlib import Path

from edm.analysis.severity import DEFAULT_THRESHOLDS, SeverityThreshold

_MAX_CONFIG_FILE_BYTES = 10 * 1024 * 1024  # 10 MB


def load_thresholds(config_path: Path | None = None) -> dict[str, SeverityThreshold]:
    """Load severity thresholds, optionally overriding defaults from a TOML file.

    The TOML file may contain a [thresholds] table with per-metric overrides.
    Only recognised metric keys (jaccard, rank_correlation, ks_statistic, mantel_r)
    are applied; unknown keys are silently ignored.

    TOML format example::

        [thresholds.jaccard]
        low_moderate = 0.75
        moderate_high = 0.45

    Args:
        config_path: Optional path to a .toml config file. If None, returns a
            copy of DEFAULT_THRESHOLDS. Operator-supplied; exempt from path
            traversal guard per CLAUDE.md security policy.

    Returns:
        Dictionary mapping metric name to SeverityThreshold.

    Raises:
        FileNotFoundError: If config_path is given but does not exist.
        ValueError: If the config file exceeds the 10 MB cap or is invalid TOML.
    """
    if config_path is None:
        return dict(DEFAULT_THRESHOLDS)

    # Operator-supplied config path — exempt from traversal guard per CLAUDE.md
    resolved = config_path.resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Config file not found: {config_path.name}")

    file_size = resolved.stat().st_size
    if file_size > _MAX_CONFIG_FILE_BYTES:
        mb = file_size / (1024 * 1024)
        cap_mb = _MAX_CONFIG_FILE_BYTES // (1024 * 1024)
        raise ValueError(
            f"Config file {config_path.name} is {mb:.1f} MB, "
            f"exceeding the {cap_mb} MB cap."
        )

    with open(resolved, "rb") as f:
        data = tomllib.load(f)

    thresholds = dict(DEFAULT_THRESHOLDS)
    toml_section = data.get("thresholds", {})

    for metric, overrides in toml_section.items():
        if metric not in thresholds:
            continue
        base = thresholds[metric]
        thresholds[metric] = SeverityThreshold(
            metric=base.metric,
            low_moderate=float(overrides.get("low_moderate", base.low_moderate)),
            moderate_high=float(overrides.get("moderate_high", base.moderate_high)),
            high_critical=float(overrides.get("high_critical", base.high_critical)),
            higher_is_better=bool(overrides.get("higher_is_better", base.higher_is_better)),
        )

    return thresholds
