"""Self-check for the wav2taste dispatcher — routing + argv rewrite, no heavy imports.

Loads cli.py directly by path so the package __init__ (torch, encoders) is never
imported; the routing logic is pure stdlib. Run: `python tests/test_cli.py`.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

_CLI_PATH = Path(__file__).resolve().parents[1] / "src" / "wav2taste" / "cli.py"
_spec = importlib.util.spec_from_file_location("wav2taste_cli_undertest", _CLI_PATH)
cli = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cli)


def _stub(seen: dict):
    def fake_import(name: str) -> types.ModuleType:
        mod = types.ModuleType(name)

        def _main() -> None:
            seen["module"] = name
            seen["argv"] = list(sys.argv)

        mod.main = _main
        return mod

    return fake_import


def main() -> None:
    # usage lists every command
    usage = cli._usage()
    for name in cli.COMMANDS:
        assert name in usage, f"{name} missing from usage"

    # every command routes to its module and rewrites sys.argv correctly
    real_import = cli.importlib.import_module
    try:
        seen: dict = {}
        cli.importlib.import_module = _stub(seen)
        cli.main(["study", "cka", "--dry"])
        assert seen["module"] == "wav2taste.study", seen
        assert seen["argv"] == ["wav2taste study", "cka", "--dry"], seen["argv"]

        cli.main(["eval", "--checkpoint", "x"])
        assert seen["module"] == "wav2taste.eval", seen
        assert seen["argv"] == ["wav2taste eval", "--checkpoint", "x"], seen["argv"]
    finally:
        cli.importlib.import_module = real_import

    # unknown command exits non-zero
    try:
        cli.main(["nope"])
    except SystemExit as e:
        assert e.code == 2, e.code
    else:
        raise AssertionError("unknown command should raise SystemExit(2)")

    # empty / --help just prints usage, no error
    cli.main([])
    cli.main(["--help"])

    print("ok: cli dispatch self-check passed")


if __name__ == "__main__":
    main()
