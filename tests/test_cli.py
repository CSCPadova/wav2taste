"""Self-check for the wav2taste dispatcher — routing + argv rewrite, no heavy imports.

Loads cli.py directly by path so the package __init__ (torch, encoders) is never
imported; the routing logic is pure stdlib and must stay testable on a bare runner.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest

_CLI_PATH = Path(__file__).resolve().parents[1] / "src" / "wav2taste" / "cli.py"
_spec = importlib.util.spec_from_file_location("wav2taste_cli_undertest", _CLI_PATH)
assert _spec is not None and _spec.loader is not None
cli = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cli)


@pytest.fixture
def routed(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Replace the lazy import with a stub that records where the dispatch landed."""
    seen: dict = {}

    def fake_import(name: str) -> types.ModuleType:
        mod = types.ModuleType(name)

        def _main() -> None:
            seen["module"] = name
            seen["argv"] = list(sys.argv)

        mod.main = _main  # type: ignore[attr-defined]
        return mod

    monkeypatch.setattr(cli.importlib, "import_module", fake_import)
    return seen


def test_usage_lists_every_command() -> None:
    usage = cli._usage()
    for name in cli.COMMANDS:
        assert name in usage, f"{name} missing from usage"


def test_usage_names_the_extras() -> None:
    """The extras are the thing a new user trips on first, so usage has to mention them."""
    usage = cli._usage()
    assert "[train]" in usage
    assert "pip install" in usage


def test_dispatch_rewrites_argv(routed: dict) -> None:
    cli.main(["study", "cka", "--dry"])
    assert routed["module"] == "wav2taste.study"
    assert routed["argv"] == ["wav2taste study", "cka", "--dry"]


def test_dispatch_passes_flags_through(routed: dict) -> None:
    cli.main(["eval", "--checkpoint", "x"])
    assert routed["module"] == "wav2taste.eval"
    assert routed["argv"] == ["wav2taste eval", "--checkpoint", "x"]


def test_unknown_command_exits_two() -> None:
    with pytest.raises(SystemExit) as caught:
        cli.main(["nope"])
    assert caught.value.code == 2


def test_help_prints_usage_without_error() -> None:
    cli.main([])
    cli.main(["--help"])


def test_missing_extra_names_the_extra(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A plain `pip install wav2taste` leaves most commands uninstalled — that is the
    designed state, not a bug, so the message has to say which extra to add rather than
    which module Python could not find."""

    def boom(name: str) -> types.ModuleType:
        raise ImportError("No module named 'datasets'")

    monkeypatch.setattr(cli.importlib, "import_module", boom)
    with pytest.raises(SystemExit) as caught:
        cli.main(["train", "--encoder", "mfcc"])

    assert caught.value.code == 2
    err = capsys.readouterr().err
    assert "wav2taste[train]" in err
    # And what was actually missing, because an extra that is installed but broken is a
    # different problem and installing it again would not fix it.
    assert "datasets" in err


def test_core_commands_do_not_claim_an_extra() -> None:
    """`compare` only reads JSON: if it ever grows an extra, that is a decision, not a
    detail, and this test makes it visible."""
    _, extra, _ = cli.COMMANDS["compare"]
    assert extra == ""
