"""The model interface.

Every model, whatever its architecture, is wrapped in an adapter with one job:
turn 16 kHz mono audio into text. Because all adapters look the same, the
runner can evaluate any of them in exactly the same way.

To add a model type:
    1. subclass ASRModel and implement transcribe()
    2. decorate the class with @register("my_type")
    3. import the module in asr_eval/models/__init__.py
Then use `type: my_type` in a config file.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

_REGISTRY: dict[str, type["ASRModel"]] = {}


def register(type_name: str):
    def deco(cls):
        if type_name in _REGISTRY:
            raise ValueError(f"model type '{type_name}' registered twice")
        _REGISTRY[type_name] = cls
        return cls

    return deco


class ASRModel(ABC):
    def __init__(self, name: str, **options):
        self.name = name
        self.options = options

    @abstractmethod
    def transcribe(self, audio: np.ndarray, sample_rate: int) -> str:
        """Return the transcript for one utterance."""

    def describe(self) -> dict:
        """Details saved with the results so a run can be reproduced."""
        return {"name": self.name, "type": type(self).__name__, **self.options}


def build_model(spec: dict) -> ASRModel:
    spec = dict(spec)
    type_name = spec.pop("type")
    name = spec.pop("name", type_name)
    try:
        cls = _REGISTRY[type_name]
    except KeyError:
        raise ValueError(f"unknown model type '{type_name}', choose from {sorted(_REGISTRY)}") from None
    return cls(name=name, **spec)
