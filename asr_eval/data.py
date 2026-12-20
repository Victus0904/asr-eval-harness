"""Datasets.

Every dataset is a *manifest*: a JSONL file with one line per test case:

    {"id": "1089-134686-0000", "audio": "relative/or/absolute/path.flac",
     "text": "he hoped there would be stew for dinner", "meta": {"speaker": "1089"}}

Keeping datasets in one simple format means the rest of the harness never
needs to know where the data came from. To add a new dataset, write a script
that produces a manifest (see scripts/prepare_librispeech.py).
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf

TARGET_SR = 16_000  # almost every ASR model expects 16 kHz mono audio


@dataclass
class Sample:
    id: str
    audio_path: Path
    reference: str
    meta: dict = field(default_factory=dict)


def load_manifest(path: str | Path, limit: int | None = None, seed: int = 0) -> list[Sample]:
    """Read a manifest. If `limit` is set, take a reproducible random subset."""
    path = Path(path)
    samples = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            for key in ("id", "audio", "text"):
                if key not in row:
                    raise ValueError(f"{path}:{line_no}: missing field '{key}'")
            audio = Path(row["audio"])
            if not audio.is_absolute():
                audio = path.parent / audio  # paths are relative to the manifest
            samples.append(Sample(str(row["id"]), audio, row["text"], row.get("meta", {})))

    ids = [s.id for s in samples]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: sample ids must be unique")

    if limit is not None and limit < len(samples):
        # Sort first so the subset does not depend on file order, then sample with a seed.
        samples = sorted(samples, key=lambda s: s.id)
        samples = random.Random(seed).sample(samples, limit)
    return sorted(samples, key=lambda s: s.id)


def load_audio(path: str | Path, target_sr: int = TARGET_SR) -> np.ndarray:
    """Load audio as mono float32 at `target_sr`."""
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)  # downmix to mono
    if sr != target_sr:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(sr, target_sr)
        audio = resample_poly(audio, target_sr // g, sr // g).astype(np.float32)
    return audio
