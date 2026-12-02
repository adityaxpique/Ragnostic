"""Typer CLI entry point."""

from __future__ import annotations

import typer

from ragnostic import __version__

app = typer.Typer(
    help="Ragnostic: diagnose why a RAG pipeline fails, prescribe the fix, prove it.",
    no_args_is_help=True,
    add_completion=False,
)


@app.callback()
def main() -> None:
    """Ragnostic: diagnose why a RAG pipeline fails, prescribe the fix, prove it."""


@app.command()
def version() -> None:
    """Print the version."""
    typer.echo(__version__)
