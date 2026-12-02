"""Command line interface of the WRC predictor.

Phase 0 only provides the entry point; the real commands (`fetch`, `backtest`, `predict`,
`evaluate`, `readme`) are added by the later phases of the roadmap.
"""

from importlib.metadata import version

import typer

app = typer.Typer(help="WRC predictor", no_args_is_help=True)


@app.callback()
def main() -> None:
    """Predict the final RC1 order of WRC rallies."""


@app.command("version")
def show_version() -> None:
    """Show the installed version."""
    typer.echo(version("wrc-predictor"))
