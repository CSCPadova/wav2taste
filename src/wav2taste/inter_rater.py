"""Inter-annotator agreement constants per source and taste.

Single source of truth for the human-rater ceiling used in the human-ceiling
study. The numbers below come from the two rated sources of the dataset:

  - perceptual-validation: 49 raters, 20 dishes, leave-one-out + pairwise r
  - tasty-musicgen:        436 raters, 100 songs, country-z pooled r

The annotated-corpus source (training-only) has no inter-rater measurement
available; it is deliberately absent from these tables. tasty-musicgen has no
spicy column — spicy was not measured for that source. The human-ceiling study
skips those cells with a logged note rather than fabricating values.
"""

from __future__ import annotations

# Leave-one-out (rater vs. group mean) for perceptual-validation,
# country-z pooled for tasty-musicgen.
# Higher of the two estimators when both exist; this is the natural "ceiling"
# for an individual rater on the consensus signal.
INTER_RATER_R: dict[str, dict[str, float]] = {
    "perceptual-validation": {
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
    "perceptual-validation": {
        "salty": 0.308,
        "sweet": 0.574,
        "sour": 0.596,
        "bitter": 0.435,
        "spicy": 0.508,
    },
}

# Single human rater's leave-one-out ERROR against the consensus, in [0,1] rating
# units, for perceptual-validation. This is the error-metric ceiling: how far an
# average individual rater sits from the mean of the others, directly comparable
# to the model's MAE/RMSE. Computed from the 49-rater study (Likert 1-7 rescaled
# (x-1)/6) by the leave-one-out recipe. Macro: MAE 0.227, RMSE 0.280.
# tasty-musicgen has no comparable per-rater error estimate here; its consensus is
# near the noise floor (Krippendorff alpha ~0.1-0.2, mean pairwise rater distance
# ~0.29 on the 0-1 scale), so it is deliberately absent.
INTER_RATER_MAE: dict[str, dict[str, float]] = {
    "perceptual-validation": {
        "salty": 0.252,
        "sweet": 0.211,
        "sour": 0.210,
        "bitter": 0.227,
        "spicy": 0.237,
    },
}

INTER_RATER_RMSE: dict[str, dict[str, float]] = {
    "perceptual-validation": {
        "salty": 0.301,
        "sweet": 0.269,
        "sour": 0.260,
        "bitter": 0.281,
        "spicy": 0.290,
    },
}

# Sources for which we have NO inter-rater data; the human-ceiling study must
# explicitly skip these and report them as "unavailable" rather than as 0.
SOURCES_WITHOUT_CEILING: tuple[str, ...] = ("annotated-corpus",)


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
