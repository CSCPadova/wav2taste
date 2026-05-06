"""Project-wide constants."""

from __future__ import annotations

# The 5 taste rating columns this project predicts.
# Order matters: the model's output vector follows this order.
TARGETS: tuple[str, ...] = ("sweet", "bitter", "salty", "sour", "spicy")

# Hugging Face dataset to load by default.
DATASET_ID: str = "csc-unipd/norm-sonic-seasoning"
