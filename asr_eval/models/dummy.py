"""A fake model for testing the harness itself.

It ignores the audio and always returns the same text. Use it to check that
data loading, scoring and reporting work before downloading real models.
"""

from __future__ import annotations

import numpy as np

from .base import ASRModel, register


@register("constant")
class ConstantModel(ASRModel):
    def __init__(self, name: str, text: str = "", **options):
        super().__init__(name, text=text, **options)
        self.text = text

    def transcribe(self, audio: np.ndarray, sample_rate: int) -> str:
        return self.text
