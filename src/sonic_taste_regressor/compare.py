"""Aggregate run summaries into a paper-ready comparison table.

Reads ``runs/<name>/summary.json`` for each given run (or every subdir of
``--runs-dir``) and prints a per-target table comparing **test-set** metrics
across methods. Writes Markdown and LaTeX versions next to ``--output``.

Both ``train.py`` and ``sota.py`` write summaries with a ``test_metrics`` key
holding ``{target: {n, pearson_r, mae, rmse}}`` — that's what we read here.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Any

from sonic_taste_regressor.constants import TARGETS

log = logging.getLogger(__name__)

METRICS = (
    ("pearson_r",  "Pearson r",  True),   # higher is better
    ("spearman_r", "Spearman r", True),
    ("mae",        "MAE",        False),
    ("rmse",       "RMSE",       False),
)

_SIGNED_METRICS = ("pearson_r", "spearman_r")


def _load(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return None


def _test_metrics(summary: dict[str, Any]) -> dict[str, dict[str, float]] | None:
    """train.py and sota.py both store this under 'test_metrics' (default split)."""
    return summary.get("test_metrics")


def _fmt(v: float | None, metric: str) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    return f"{v:+.3f}" if metric in _SIGNED_METRICS else f"{v:.3f}"


def _fmt_tex(v: float | None, metric: str) -> str:
    return "--" if v is None or (isinstance(v, float) and math.isnan(v)) else (
        f"{v:+.3f}" if metric in _SIGNED_METRICS else f"{v:.3f}"
    )


def _best_idx(values: list[float | None], higher_is_better: bool) -> int | None:
    finite = [(i, v) for i, v in enumerate(values) if v is not None and not math.isnan(v)]
    if not finite:
        return None
    return max(finite, key=lambda kv: kv[1])[0] if higher_is_better else min(finite, key=lambda kv: kv[1])[0]


def _collect(rows, metric):
    """Return list[(name, list[per-target value], mean)] for one metric."""
    out = []
    for name, m in rows:
        vals: list[float | None] = []
        for t in TARGETS:
            raw = m.get(t, {}).get(metric)
            try:
                v = float(raw) if raw is not None else float("nan")
            except (TypeError, ValueError):
                v = float("nan")
            vals.append(None if math.isnan(v) else v)
        finite = [v for v in vals if v is not None]
        mean = sum(finite) / len(finite) if finite else float("nan")
        out.append((name, vals, mean))
    return out


def _markdown_table(rows, metric_key, title, higher_is_better):
    table = _collect(rows, metric_key)
    per_target_best = []
    for col_idx in range(len(TARGETS)):
        col_vals = [r[1][col_idx] for r in table]
        per_target_best.append(_best_idx(col_vals, higher_is_better))
    mean_best = _best_idx([r[2] for r in table], higher_is_better)

    header = "| method | " + " | ".join(TARGETS) + " | mean |"
    sep = "|" + "|".join(["---"] * (len(TARGETS) + 2)) + "|"
    lines = [f"### Test {title}", "", header, sep]
    for row_idx, (name, vals, mean) in enumerate(table):
        cells = []
        for col_idx, v in enumerate(vals):
            cell = _fmt(v, metric_key)
            if per_target_best[col_idx] == row_idx and v is not None:
                cell = f"**{cell}**"
            cells.append(cell)
        mean_cell = _fmt(mean, metric_key)
        if mean_best == row_idx and not math.isnan(mean):
            mean_cell = f"**{mean_cell}**"
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {mean_cell} |")
    return "\n".join(lines)


def _latex_table(rows, metric_key, title, higher_is_better):
    table = _collect(rows, metric_key)
    per_target_best = []
    for col_idx in range(len(TARGETS)):
        col_vals = [r[1][col_idx] for r in table]
        per_target_best.append(_best_idx(col_vals, higher_is_better))
    mean_best = _best_idx([r[2] for r in table], higher_is_better)

    cols = "l" + "r" * (len(TARGETS) + 1)
    header = " & ".join(["method", *TARGETS, "mean"]) + r" \\"
    out = [
        f"% Test {title}",
        r"\begin{tabular}{" + cols + "}",
        r"\toprule",
        header,
        r"\midrule",
    ]
    for row_idx, (name, vals, mean) in enumerate(table):
        cells = []
        for col_idx, v in enumerate(vals):
            cell = _fmt_tex(v, metric_key)
            if per_target_best[col_idx] == row_idx and v is not None:
                cell = r"\textbf{" + cell + "}"
            cells.append(cell)
        mean_cell = _fmt_tex(mean, metric_key)
        if mean_best == row_idx and not math.isnan(mean):
            mean_cell = r"\textbf{" + mean_cell + "}"
        safe_name = name.replace("_", r"\_")
        out.append(safe_name + " & " + " & ".join(cells) + " & " + mean_cell + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def main() -> None:
    p = argparse.ArgumentParser(description="Build a paper-ready comparison table.")
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p.add_argument(
        "--include", nargs="*", default=None,
        help="Specific run dir names under --runs-dir (default: all subdirs).",
    )
    p.add_argument("--order", nargs="*", default=None,
                   help="Optional explicit row order (run names).")
    p.add_argument("--output", type=Path, default=Path("runs/comparison.md"))
    p.add_argument("--latex", type=Path, default=Path("runs/comparison.tex"))
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.include:
        run_paths = [args.runs_dir / r for r in args.include]
    else:
        run_paths = sorted(p for p in args.runs_dir.iterdir() if p.is_dir())

    rows: list[tuple[str, dict[str, dict[str, float]]]] = []
    for path in run_paths:
        summary = _load(path / "summary.json")
        if summary is None:
            log.warning("skipping %s: no summary.json", path)
            continue
        metrics = _test_metrics(summary)
        if not metrics:
            log.warning("skipping %s: no test_metrics in summary", path)
            continue
        rows.append((path.name, metrics))

    if not rows:
        log.warning("no runs to compare")
        return

    if args.order:
        index = {n: i for i, n in enumerate(args.order)}
        rows.sort(key=lambda kv: index.get(kv[0], len(args.order)))

    md_blocks = ["# Encoder ablation — test-set comparison", ""]
    tex_blocks: list[str] = []
    for key, title, higher_is_better in METRICS:
        md_blocks.append(_markdown_table(rows, key, title, higher_is_better))
        md_blocks.append("")
        tex_blocks.append(_latex_table(rows, key, title, higher_is_better))
        tex_blocks.append("")

    md = "\n".join(md_blocks)
    tex = "\n".join(tex_blocks)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(md)
    args.latex.write_text(tex)
    print(md)
    log.info("wrote %s and %s", args.output, args.latex)


if __name__ == "__main__":
    main()
