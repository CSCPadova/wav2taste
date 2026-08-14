"""Single entry point for the whole toolkit: ``wav2taste <command> [args...]``.

ponytail: thin dispatcher. Every subcommand keeps its own ``argparse`` in its own
module; this just routes to that module's ``main()`` by rewriting ``sys.argv``. No
argument definitions are duplicated here, and modules are imported lazily so a command
whose extra is not installed never breaks the rest of the CLI.

Since the dependencies are split into extras, "not installed" is the *normal* state for
most commands: a plain ``pip install wav2taste`` gets you inference and nothing else. So
an ImportError here is not a crash to report, it is a missing extra to name — the raw
``ModuleNotFoundError: No module named 'datasets'`` tells you what Python could not find,
which is rarely what you needed to know.
"""

from __future__ import annotations

import importlib
import sys

PROG = "wav2taste"

# subcommand -> (module providing main(), extra it needs or "" for the core, one-line help)
COMMANDS: dict[str, tuple[str, str, str]] = {
    "cache": ("wav2taste.cache", "train", "Precompute frozen-encoder embeddings for one encoder."),
    "train": ("wav2taste.train", "train", "Train the MLP head against cached embeddings."),
    "eval": ("wav2taste.eval", "train", "Evaluate a saved checkpoint on a split."),
    "sota": ("wav2taste.sota", "encoders", "Reference baseline: the five external AST regressors."),
    "compare": ("wav2taste.compare", "", "Aggregate runs/*/summary.json into a comparison table."),
    "study": ("wav2taste.study", "analysis", "Paper studies (fusion, cka, saliency, …)."),
    "export": ("wav2taste.export", "onnx", "Export an encoder to ONNX."),
    "extract": ("wav2taste.extract", "onnx", "Mass-extract embeddings over a corpus."),
    "fma-cache": ("wav2taste.fma_cache", "train", "Cache embeddings over the FMA corpus."),
    "jamendo-cache": (
        "wav2taste.mtgjamendo_cache", "train", "Cache embeddings over the MTG-Jamendo corpus."
    ),
}


def _usage() -> str:
    width = max(len(name) for name in COMMANDS)
    lines = [f"usage: {PROG} <command> [args...]", "", "commands:"]
    for name, (_, extra, help_) in COMMANDS.items():
        suffix = f"  [{extra}]" if extra else ""
        lines.append(f"  {name:<{width}}  {help_}{suffix}")
    lines += [
        "",
        "[extra] marks a command that needs an optional dependency group:",
        f"  pip install '{PROG}[train]'      # or [analysis], [encoders], [onnx], [all]",
        "",
        f"Run `{PROG} <command> --help` for a command's own options.",
    ]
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
    module_name, extra, _ = entry
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        if not extra:
            raise
        # Name the extra *and* what was actually missing: the second half matters when a
        # transitive dependency is broken rather than absent, and then installing the
        # extra again would not help.
        print(
            f"{PROG} {cmd}: needs the '{extra}' extra, which is not installed.\n"
            f"  pip install '{PROG}[{extra}]'\n"
            f"(missing: {exc})",
            file=sys.stderr,
        )
        raise SystemExit(2) from exc
    # Hand the remaining args to the subcommand's own argparse via sys.argv;
    # argv[0] shapes its --help/usage line, e.g. "wav2taste study".
    sys.argv = [f"{PROG} {cmd}", *rest]
    module.main()


if __name__ == "__main__":
    main()
