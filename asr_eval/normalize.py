"""Text normalization.

WER compares words exactly, so "Mr. Smith" vs "mister smith" counts as errors
even when the model heard correctly. Normalizing both the reference and the
model output before scoring removes formatting differences so that WER
measures recognition, not style.

Always report which normalizer you used: WER numbers from different
normalizers are not comparable.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Callable

# Keep letters, digits, apostrophes inside words and whitespace.
_DROP = re.compile(r"[^\w\s']")
_SPACES = re.compile(r"\s+")


def basic(text: str) -> str:
    """Lowercase, strip accents' combining marks, drop punctuation, collapse spaces."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = text.replace("\u2019", "'")  # curly apostrophe -> straight
    text = _DROP.sub(" ", text)
    text = re.sub(r"(^|\s)'+|'+(\s|$)", " ", text)  # quotes, not apostrophes in words
    return _SPACES.sub(" ", text).strip()


def none(text: str) -> str:
    """No normalization at all (useful to see how much normalization matters)."""
    return text.strip()


NORMALIZERS: dict[str, Callable[[str], str]] = {"basic": basic, "none": none}


def get_normalizer(name: str) -> Callable[[str], str]:
    try:
        return NORMALIZERS[name]
    except KeyError:
        raise ValueError(f"unknown normalizer '{name}', choose from {sorted(NORMALIZERS)}") from None
