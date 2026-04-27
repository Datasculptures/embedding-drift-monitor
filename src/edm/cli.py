"""Command-line interface for EDM."""

import click

from edm import __version__


@click.group()
@click.version_option(version=__version__, prog_name="edm")
def main() -> None:
    """Embedding Drift Monitor — quantify drift between embedding spaces."""


@main.command()
def compare() -> None:
    """Compare two embedding matrices and report drift metrics."""
    click.echo("Not yet implemented (Phase 1).")


if __name__ == "__main__":
    main()
