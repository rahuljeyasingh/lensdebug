"""nnsight backend (planned).

Arrives with attribution graphs, because circuit-tracer drives Gemma 3
transcoders through nnsight. It will implement the same ModelAdapter
interface, so nothing above this layer changes when it lands.
"""

from __future__ import annotations

from .base import ModelAdapter


class NNsightAdapter(ModelAdapter):  # pragma: no cover - placeholder
    backend = "nnsight"

    @classmethod
    def load(cls, model_name: str, **kwargs) -> NNsightAdapter:
        raise NotImplementedError(
            "The nnsight backend is not implemented yet; use backend='tl_bridge'."
        )
