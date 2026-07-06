"""Single entry point for the whole toolkit: ``wav2taste <command> [args...]``.

ponytail: thin dispatcher. Every subcommand keeps its own ``argparse`` in its own
module; this just routes to that module's ``main()`` by rewriting ``sys.argv``. No
argument definitions are duplicated here, and modules are imported lazily so an
optional-dep command (``export``/``extract`` need the ``onnx`` extra) never breaks
the rest of the CLI.
"""

from __future__ import annotations

import importlib
import sys

PROG = "wav2taste"

# subcommand -> (module providing main(), one-line help)
COMMANDS: dict[str, tuple[str, str]] = {
    "cache": ("wav2taste.cache", "Precompute frozen-encoder embeddings for one encoder."),
    "train": ("wav2taste.train", "Train the MLP head against cached embeddings."),
    "eval": ("wav2taste.eval", "Evaluate a saved checkpoint on a split."),
    "sota": ("wav2taste.sota", "Reference baseline: the five external AST regressors."),
    "compare": ("wav2taste.compare", "Aggregate runs/*/summary.json into a comparison table."),
    "study": ("wav2taste.study", "Paper studies (fusion, cka, saliency, …) — see `study --help`."),
    "export": ("wav2taste.export", "Export an encoder to ONNX (needs the `onnx` extra)."),
    "extract": ("wav2taste.extract", "Mass-extract embeddings over a corpus (needs the `onnx` extra)."),
    "fma-cache": ("wav2taste.fma_cache", "Cache embeddings over the FMA distractor corpus."),
    "jamendo-cache": ("wav2taste.mtgjamendo_cache", "Cache embeddings over the MTG-Jamendo corpus."),
}


def _usage() -> str:
    width = max(len(name) for name in COMMANDS)
    lines = [f"usage: {PROG} <command> [args...]", "", "commands:"]
    lines += [f"  {name:<{width}}  {help_}" for name, (_, help_) in COMMANDS.items()]
    lines += ["", f"Run `{PROG} <command> --help` for a command's own options."]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(_usage())
        return
    cmd, rest = argv[0], argv[1:]
    entry = COMMANDS.get(cmd)
    if entry is None:
        print(f"{PROG}: unknown command {cmd!r}\n", file=sys.stderr)
        print(_usage(), file=sys.stderr)
        raise SystemExit(2)
    module_name, _ = entry
    module = importlib.import_module(module_name)
    # Hand the remaining args to the subcommand's own argparse via sys.argv;
    # argv[0] shapes its --help/usage line, e.g. "wav2taste study".
    sys.argv = [f"{PROG} {cmd}", *rest]
    module.main()


if __name__ == "__main__":
    main()
