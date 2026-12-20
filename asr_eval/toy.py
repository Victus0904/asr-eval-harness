"""A tiny synthetic dataset for testing the harness without downloads.

The "audio" is just tones, so no real model can transcribe it. It exists only
to check that loading, resampling, scoring and reporting work end to end.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf

SENTENCES = [
    "the cat sat on the mat",
    "she sells sea shells by the sea shore",
    "a quick brown fox jumps over the lazy dog",
    "Mr. Smith paid twenty dollars!",
    "it's a sunny day",
]


def make_toy_dataset(out_dir: str | Path) -> Path:
    out_dir = Path(out_dir)
    (out_dir / "audio").mkdir(parents=True, exist_ok=True)
    manifest = out_dir / "manifest.jsonl"
    with manifest.open("w", encoding="utf-8") as f:
        for i, text in enumerate(SENTENCES):
            # Alternate sample rates so resampling gets exercised.
            sr = 16_000 if i % 2 == 0 else 22_050
            t = np.arange(int(sr * (1 + 0.5 * i))) / sr
            tone = 0.1 * np.sin(2 * np.pi * (220 + 110 * i) * t).astype(np.float32)
            path = out_dir / "audio" / f"toy{i}.wav"
            sf.write(path, tone, sr)
            row = {"id": f"toy{i}", "audio": f"audio/{path.name}", "text": text,
                   "meta": {"sample_rate": sr}}
            f.write(json.dumps(row) + "\n")
    return manifest
