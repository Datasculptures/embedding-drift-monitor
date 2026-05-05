"""Tests for edm.config.thresholds."""

import pytest

from edm.analysis.severity import DEFAULT_THRESHOLDS, SeverityThreshold
from edm.config.thresholds import load_thresholds

# ---------------------------------------------------------------------------
# Default behaviour (no config file)
# ---------------------------------------------------------------------------


def test_load_none_returns_defaults() -> None:
    """load_thresholds(None) returns a copy of DEFAULT_THRESHOLDS."""
    result = load_thresholds(None)
    assert set(result.keys()) == set(DEFAULT_THRESHOLDS.keys())


def test_load_none_is_copy() -> None:
    """Mutating the returned dict does not affect DEFAULT_THRESHOLDS."""
    result = load_thresholds(None)
    result.pop("jaccard")
    assert "jaccard" in DEFAULT_THRESHOLDS


def test_load_none_default_values_match() -> None:
    """Returned thresholds match defaults when no config is given."""
    result = load_thresholds(None)
    for key, thresh in DEFAULT_THRESHOLDS.items():
        assert result[key].low_moderate == thresh.low_moderate
        assert result[key].higher_is_better == thresh.higher_is_better


# ---------------------------------------------------------------------------
# TOML override
# ---------------------------------------------------------------------------


def test_load_toml_overrides_single_metric(tmp_path: pytest.TempPathFactory) -> None:
    """A TOML file with one override changes only that threshold."""
    config = tmp_path / "edm.toml"  # type: ignore[operator]
    config.write_text(
        "[thresholds.jaccard]\nlow_moderate = 0.75\n",
        encoding="utf-8",
    )
    result = load_thresholds(config)  # type: ignore[arg-type]
    assert result["jaccard"].low_moderate == 0.75
    # Other metrics remain at defaults
    expected_rc = DEFAULT_THRESHOLDS["rank_correlation"].low_moderate
    assert result["rank_correlation"].low_moderate == expected_rc


def test_load_toml_overrides_multiple_fields(tmp_path: pytest.TempPathFactory) -> None:
    """Multiple fields can be overridden in one TOML section."""
    config = tmp_path / "edm.toml"  # type: ignore[operator]
    config.write_text(
        "[thresholds.ks_statistic]\nlow_moderate = 0.05\nmoderate_high = 0.15\n",
        encoding="utf-8",
    )
    result = load_thresholds(config)  # type: ignore[arg-type]
    assert result["ks_statistic"].low_moderate == 0.05
    assert result["ks_statistic"].moderate_high == 0.15
    # Unspecified field stays at default
    assert result["ks_statistic"].high_critical == DEFAULT_THRESHOLDS["ks_statistic"].high_critical


def test_load_toml_unknown_metric_ignored(tmp_path: pytest.TempPathFactory) -> None:
    """Unknown metric keys in the TOML are silently ignored."""
    config = tmp_path / "edm.toml"  # type: ignore[operator]
    config.write_text(
        "[thresholds.nonexistent_metric]\nlow_moderate = 0.5\n",
        encoding="utf-8",
    )
    result = load_thresholds(config)  # type: ignore[arg-type]
    assert "nonexistent_metric" not in result


def test_load_toml_empty_thresholds_section(tmp_path: pytest.TempPathFactory) -> None:
    """An empty [thresholds] section returns unmodified defaults."""
    config = tmp_path / "edm.toml"  # type: ignore[operator]
    config.write_text("[thresholds]\n", encoding="utf-8")
    result = load_thresholds(config)  # type: ignore[arg-type]
    for key in DEFAULT_THRESHOLDS:
        assert result[key].low_moderate == DEFAULT_THRESHOLDS[key].low_moderate


def test_load_toml_no_thresholds_key(tmp_path: pytest.TempPathFactory) -> None:
    """A TOML file without a [thresholds] section returns unmodified defaults."""
    config = tmp_path / "edm.toml"  # type: ignore[operator]
    config.write_text("[other_section]\nfoo = 1\n", encoding="utf-8")
    result = load_thresholds(config)  # type: ignore[arg-type]
    for key in DEFAULT_THRESHOLDS:
        assert result[key].low_moderate == DEFAULT_THRESHOLDS[key].low_moderate


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


def test_missing_file_raises(tmp_path: pytest.TempPathFactory) -> None:
    """A non-existent config file raises FileNotFoundError."""
    from pathlib import Path

    missing = Path(str(tmp_path)) / "nonexistent.toml"
    with pytest.raises(FileNotFoundError):
        load_thresholds(missing)


def test_file_too_large_raises(
    tmp_path: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A config file exceeding 10 MB raises ValueError."""
    from pathlib import Path

    import edm.config.thresholds as mod

    config = tmp_path / "big.toml"  # type: ignore[operator]
    config.write_text("[thresholds]\n", encoding="utf-8")

    original_check = mod._MAX_CONFIG_FILE_BYTES
    monkeypatch.setattr(mod, "_MAX_CONFIG_FILE_BYTES", 0)
    try:
        with pytest.raises(ValueError, match="MB cap"):
            load_thresholds(Path(str(config)))
    finally:
        monkeypatch.setattr(mod, "_MAX_CONFIG_FILE_BYTES", original_check)


def test_returns_severity_threshold_instances() -> None:
    """All returned values are SeverityThreshold instances."""
    result = load_thresholds(None)
    for v in result.values():
        assert isinstance(v, SeverityThreshold)
