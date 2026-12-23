"""CLI error messages. No real LLM and no network."""

import sys

import anthropic
import httpx2
import pytest

import triage.__main__ as cli


@pytest.fixture
def run_cli(monkeypatch):
    """Run main() with a model call that fails with `error`."""

    def run(error: Exception) -> int:
        def fail(*args):
            raise error

        monkeypatch.setattr(cli, "build_graph", lambda registry: None)
        monkeypatch.setattr(cli, "run_task", fail)
        monkeypatch.setattr(sys, "argv", ["triage", "task"])
        return cli.main()

    return run


def rejected_key() -> Exception:
    response = httpx2.Response(401, request=httpx2.Request("POST", "https://api.example.com"))
    return anthropic.AuthenticationError("invalid x-api-key", response=response, body=None)


@pytest.mark.parametrize("error", [TypeError("Could not resolve authentication method"), rejected_key()])
def test_missing_or_invalid_key_gives_a_short_message(run_cli, capsys, error):
    assert run_cli(error) == 2
    assert "set ANTHROPIC_API_KEY" in capsys.readouterr().err


def test_other_type_errors_are_not_hidden(run_cli):
    with pytest.raises(TypeError, match="a real bug"):
        run_cli(TypeError("a real bug"))
