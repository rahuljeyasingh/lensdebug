"""The adapter interface: the one seam between analysis code and model backends.

Every backend (TransformerLens TransformerBridge, nnsight, plain Hugging Face)
implements :class:`ModelAdapter`. Methods above this layer only ever talk to an
adapter, so adding a backend never touches capture, storage or analysis code.
"""

from __future__ import annotations

import abc
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field

import torch

from ..hooks import HookPoint

# Called with the activation for one hook point for the whole batch, already
# detached. Shapes: residual kinds [batch, pos, d_model];
# attn_pattern [batch, head, q_pos, k_pos].
CaptureFn = Callable[[HookPoint, torch.Tensor], None]
# Receives the activation and returns the (possibly modified) activation.
InterventionFn = Callable[[torch.Tensor], torch.Tensor]


@dataclass
class ModelInfo:
    name: str
    backend: str
    architecture: str
    n_layers: int
    d_model: int
    n_heads: int
    d_vocab: int
    n_ctx: int
    dtype: str
    device: str
    n_params: int
    fingerprint: str
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Tokenized:
    """A tokenized prompt. ``token_ids`` includes any BOS the model expects."""

    text: str
    token_ids: list[int]
    str_tokens: list[str]
    truncated: bool = False

    def __len__(self) -> int:
        return len(self.token_ids)


class ModelAdapter(abc.ABC):
    """A loaded model plus everything needed to read and write its internals."""

    backend: str = "abstract"

    @property
    @abc.abstractmethod
    def info(self) -> ModelInfo: ...

    @abc.abstractmethod
    def hook_points(self) -> list[HookPoint]:
        """Every hook point this backend can capture for the loaded model."""

    @abc.abstractmethod
    def tokenize(self, text: str, max_tokens: int | None = None) -> Tokenized: ...

    @property
    @abc.abstractmethod
    def pad_token_id(self) -> int: ...

    @abc.abstractmethod
    def run_with_capture(
        self,
        tokens: torch.Tensor,
        hooks: list[HookPoint],
        on_activation: CaptureFn,
        interventions: Mapping[HookPoint, InterventionFn] | None = None,
    ) -> torch.Tensor:
        """Run a forward pass on ``tokens`` [batch, pos] and stream activations.

        ``on_activation`` is called once per hook point as the forward pass
        reaches it, so callers can move each tensor off the GPU straight away.
        Interventions run before capture at the same hook point, so captured
        values reflect the intervention. Returns final logits [batch, pos, vocab]
        on the model's device.
        """

    def run_with_intervention(
        self, tokens: torch.Tensor, interventions: Mapping[HookPoint, InterventionFn]
    ) -> torch.Tensor:
        return self.run_with_capture(tokens, [], lambda *_: None, interventions)

    @abc.abstractmethod
    def unembed(self, resid: torch.Tensor) -> torch.Tensor:
        """Map residual-stream vectors [..., d_model] to logits [..., vocab]
        through the final norm and unembedding (the logit lens)."""

    @abc.abstractmethod
    def decode(self, token_ids: list[int]) -> list[str]:
        """One string per token id."""

    def close(self) -> None:
        """Release the model and any GPU memory it holds."""
