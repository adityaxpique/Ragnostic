from typer.testing import CliRunner

from ragnostic.cli import app


def test_help_runs() -> None:
    result = CliRunner().invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "ragnostic" in result.output.lower() or "Usage" in result.output
