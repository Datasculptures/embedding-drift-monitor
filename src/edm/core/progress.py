"""Lightweight stderr progress reporting for long-running EDM operations."""

import sys
from types import TracebackType


class ProgressReporter:
    """Context manager for stderr progress reporting with quiet mode suppression.

    Usage::

        with ProgressReporter(quiet=args.quiet) as progress:
            progress.emit("Loading embeddings...")
            ...

    Args:
        quiet: If True, all emit() calls are silently ignored.
    """

    def __init__(self, quiet: bool = False) -> None:
        self._quiet = quiet

    def __enter__(self) -> "ProgressReporter":
        """Enter the context manager."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Exit the context manager (no cleanup required)."""

    def emit(self, message: str) -> None:
        """Write a progress message to stderr unless quiet mode is active.

        Args:
            message: The message to write.
        """
        if not self._quiet:
            print(message, file=sys.stderr, flush=True)
