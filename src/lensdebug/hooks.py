"""Backend-independent names for the places we can read or write inside a model.

Analysis code never sees backend hook names. It asks for a :class:`HookPoint`
such as ``HookPoint("resid_post", 3)`` and each adapter maps that to whatever
its backend calls the same tensor.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum


class HookKind(str, Enum):
    """The activation kinds every backend must expose, per layer."""

    # Listed in the order the forward pass reaches them inside a block.
    RESID_PRE = "resid_pre"  # residual stream entering the block   [pos, d_model]
    ATTN_PATTERN = "attn_pattern"  # softmax attention weights        [head, q_pos, k_pos]
    ATTN_OUT = "attn_out"  # attention output added to the stream    [pos, d_model]
    MLP_OUT = "mlp_out"  # MLP output added to the stream            [pos, d_model]
    RESID_POST = "resid_post"  # residual stream leaving the block   [pos, d_model]

    @property
    def per_head(self) -> bool:
        return self is HookKind.ATTN_PATTERN


ALL_KINDS: tuple[HookKind, ...] = tuple(HookKind)
_KIND_ORDER = {k: i for i, k in enumerate(HookKind)}
RESIDUAL_KINDS: tuple[HookKind, ...] = tuple(k for k in HookKind if not k.per_head)

_NAME_RE = re.compile(r"^L(?P<layer>\d+)\.(?P<kind>[a-z_]+)$")


@dataclass(frozen=True)
class HookPoint:
    """One activation site: a kind at a layer. Serialises as ``"L3.resid_post"``."""

    layer: int
    kind: HookKind

    def __init__(self, kind: HookKind | str, layer: int):
        object.__setattr__(self, "kind", HookKind(kind))
        object.__setattr__(self, "layer", int(layer))

    @property
    def name(self) -> str:
        return f"L{self.layer}.{self.kind.value}"

    @classmethod
    def parse(cls, name: str) -> HookPoint:
        m = _NAME_RE.match(name)
        if not m:
            raise ValueError(f"Not a hook point name: {name!r} (expected e.g. 'L3.resid_post')")
        return cls(m["kind"], int(m["layer"]))

    def __str__(self) -> str:
        return self.name

    def __lt__(self, other: HookPoint) -> bool:
        """Order by layer, then by position inside the block."""
        return self._key() < other._key()

    def _key(self) -> tuple[int, int]:
        return (self.layer, _KIND_ORDER[self.kind])


def all_hook_points(n_layers: int, kinds: tuple[HookKind, ...] = ALL_KINDS) -> list[HookPoint]:
    return [HookPoint(k, layer) for layer in range(n_layers) for k in kinds]


def resolve_hooks(
    spec: str | list[str] | None, n_layers: int
) -> list[HookPoint]:
    """Turn a user hook spec into hook points.

    Accepts ``None`` or ``"all"`` (every kind at every layer), a list of names
    like ``"L3.resid_post"``, or kind-only names like ``"resid_post"`` meaning
    that kind at every layer.
    """
    if spec is None or spec == "all":
        return all_hook_points(n_layers)
    if isinstance(spec, str):
        spec = [spec]
    out: list[HookPoint] = []
    for item in spec:
        if item in HookKind._value2member_map_:
            out.extend(HookPoint(item, layer) for layer in range(n_layers))
        else:
            hp = HookPoint.parse(item)
            if not 0 <= hp.layer < n_layers:
                raise ValueError(f"{item}: layer out of range (model has {n_layers} layers)")
            out.append(hp)
    # de-duplicate, keep a stable order
    return sorted(set(out))
