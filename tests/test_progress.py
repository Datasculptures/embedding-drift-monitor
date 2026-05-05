"""Tests for edm.core.progress."""

import sys
from io import StringIO

import pytest

from edm.core.progress import ProgressReporter


def test_emit_writes_to_stderr(capsys: pytest.CaptureFixture[str]) -> None:
    """emit() writes to stderr when quiet=False."""
    reporter = ProgressReporter(quiet=False)
    reporter.emit("hello")
    captured = capsys.readouterr()
    assert "hello" in captured.err


def test_emit_quiet_suppresses(capsys: pytest.CaptureFixture[str]) -> None:
    """emit() is silent when quiet=True."""
    reporter = ProgressReporter(quiet=True)
    reporter.emit("should not appear")
    captured = capsys.readouterr()
    assert captured.err == ""


def test_context_manager_returns_self() -> None:
    """__enter__ returns the ProgressReporter instance."""
    reporter = ProgressReporter()
    with reporter as r:
        assert r is reporter


def test_context_manager_exit_no_exception() -> None:
    """__exit__ does not raise on clean exit."""
    with ProgressReporter():
        pass


def test_context_manager_exit_propagates_exception() -> None:
    """Exceptions inside the with block propagate normally."""
    with pytest.raises(RuntimeError, match="test error"), ProgressReporter():
        raise RuntimeError("test error")


def test_multiple_emits(capsys: pytest.CaptureFixture[str]) -> None:
    """Multiple emit() calls each write a separate line."""
    reporter = ProgressReporter(quiet=False)
    reporter.emit("step 1")
    reporter.emit("step 2")
    captured = capsys.readouterr()
    assert "step 1" in captured.err
    assert "step 2" in captured.err


def test_quiet_default_is_false() -> None:
    """ProgressReporter is not quiet by default."""
    reporter = ProgressReporter()
    buf = StringIO()
    orig = sys.stderr
    sys.stderr = buf
    try:
        reporter.emit("visible")
    finally:
        sys.stderr = orig
    assert "visible" in buf.getvalue()
