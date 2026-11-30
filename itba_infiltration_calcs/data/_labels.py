"""Shared interpretation of recorded baseline labels."""

import re

import pandas as pd


def is_baseline_label(target: object) -> bool:
    """Recognize a baseline annotation or an unambiguous zero-Pa target."""
    label = "" if pd.isna(target) else str(target).strip()
    if re.search(r"\b(?:baseline|zero[ -]?flow)\b", label, re.IGNORECASE):
        return True
    numbers = re.findall(
        r"(?<![\w.])([+-]?\d+(?:\.\d+)?)\s*pa\b", label, re.IGNORECASE
    )
    if len(numbers) == 1:
        return float(numbers[0]) == 0
    return bool(re.fullmatch(r"[+-]?0(?:\.0+)?", label))

