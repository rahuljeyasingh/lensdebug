"""Model backends behind one adapter interface."""

from __future__ import annotations

from typing import Any

from .base import ModelAdapter, ModelInfo, Tokenized
from .tl_bridge import TransformerBridgeAdapter

BACKENDS = {
    "tl_bridge": TransformerBridgeAdapter,
}


def load_model(model_name: str, backend: str = "tl_bridge", **kwargs: Any) -> ModelAdapter:
    """Load ``model_name`` with the chosen backend and return its adapter."""
    if backend == "nnsight":
        from .nnsight_backend import NNsightAdapter

        return NNsightAdapter.load(model_name, **kwargs)
    try:
        cls = BACKENDS[backend]
    except KeyError:
        raise ValueError(f"Unknown backend {backend!r}; choose from {sorted(BACKENDS)}") from None
    return cls.load(model_name, **kwargs)


__all__ = ["ModelAdapter", "ModelInfo", "Tokenized", "TransformerBridgeAdapter", "load_model"]
