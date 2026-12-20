"""Hugging Face models (Whisper, wav2vec2, and other ASR checkpoints).

Uses the transformers "automatic-speech-recognition" pipeline, which handles
feature extraction and decoding for both encoder-decoder models (Whisper)
and CTC models (wav2vec2).

Requires the optional dependencies:  pip install -e ".[hf]"
"""

from __future__ import annotations

import numpy as np

from .base import ASRModel, register


@register("hf_pipeline")
class HFPipelineModel(ASRModel):
    def __init__(
        self,
        name: str,
        model_id: str,
        revision: str | None = None,
        device: str = "cpu",
        generate_kwargs: dict | None = None,
        **options,
    ):
        super().__init__(
            name,
            model_id=model_id,
            revision=revision,
            device=device,
            generate_kwargs=generate_kwargs,
            **options,
        )
        try:
            from transformers import pipeline
        except ImportError as e:
            raise ImportError('Hugging Face models need: pip install -e ".[hf]"') from e

        # Pin `revision` (a commit hash) in configs you want to reproduce exactly.
        self.pipe = pipeline(
            "automatic-speech-recognition", model=model_id, revision=revision, device=device
        )
        self.generate_kwargs = generate_kwargs or {}

    def transcribe(self, audio: np.ndarray, sample_rate: int) -> str:
        kwargs = {"generate_kwargs": self.generate_kwargs} if self.generate_kwargs else {}
        out = self.pipe({"raw": audio, "sampling_rate": sample_rate}, **kwargs)
        return out["text"].strip()
