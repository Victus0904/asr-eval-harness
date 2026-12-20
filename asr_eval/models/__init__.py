from .base import ASRModel, build_model, register

# Importing a module registers its model types.
from . import dummy  # noqa: F401
from . import hf  # noqa: F401  (transformers is only imported when a model is built)

__all__ = ["ASRModel", "build_model", "register"]
