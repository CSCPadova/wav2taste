"""Inter-annotator agreement constants per source and taste.

Single source of truth for the human-rater ceiling used in the human-ceiling
study. The numbers below are copied verbatim from:

  - pearson/valentina.md   (49 raters, 20 dishes, leave-one-out + pairwise r)
  - pearson/tasty-musicgen.md (436 raters, 100 songs, country-z pooled r)

Brayan (training-only source) has no inter-rater measurement available; it is
deliberately absent from these tables. Tasty-musicgen has no spicy column —
spicy was not measured for that source. The human-ceiling study skips those
cells with a logged note rather than fabricating values.
"""

from __future__ import annotations

# Leave-one-out (rater vs. group mean) for valentina,
# country-z pooled for tasty-musicgen.
# Higher of the two estimators when both exist; this is the natural "ceiling"
# for an individual rater on the consensus signal.
INTER_RATER_R: dict[str, dict[str, float]] = {
    "valentina": {
        "salty": 0.487,
        "sweet": 0.653,
        "sour": 0.708,
        "bitter": 0.556,
        "spicy": 0.611,
    },
    "tasty-musicgen": {
        "salty": 0.118,
        "sweet": 0.391,
        "bitter": 0.188,
        "sour": 0.309,
        # spicy: not measured for this source.
    },
}

# Pairwise (each rater pair on shared items) — a tighter lower bound on
# expected inter-rater agreement. Useful as the conservative ceiling.
INTER_RATER_R_PAIRWISE: dict[str, dict[str, float]] = {
    "valentina": {
        "salty": 0.308,
        "sweet": 0.574,
        "sour": 0.596,
        "bitter": 0.435,
        "spicy": 0.508,
    },
}

# Sources for which we have NO inter-rater data; the human-ceiling study must
# explicitly skip these and report them as "unavailable" rather than as 0.
SOURCES_WITHOUT_CEILING: tuple[str, ...] = ("brayan",)


def ceiling_for(source: str, taste: str) -> float | None:
    """Return the leave-one-out / pooled inter-rater r for (source, taste), or None."""
    src = INTER_RATER_R.get(source)
    if src is None:
        return None
    return src.get(taste)


def pairwise_ceiling_for(source: str, taste: str) -> float | None:
    """Conservative pairwise inter-rater r, or None if not available."""
    src = INTER_RATER_R_PAIRWISE.get(source)
    if src is None:
        return None
    return src.get(taste)
