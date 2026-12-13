"""TransformerLens TransformerBridge backend (the MVP default).

The bridge wraps native Hugging Face weights and exposes TransformerLens hook
names, which keeps us compatible with SAELens and circuit-tracer.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any

import torch

from ..hooks import HookKind, HookPoint, all_hook_points
from .base import CaptureFn, InterventionFn, ModelAdapter, ModelInfo, Tokenized

_BRIDGE_NAMES = {
    HookKind.RESID_PRE: "blocks.{layer}.hook_resid_pre",
    HookKind.RESID_POST: "blocks.{layer}.hook_resid_post",
    HookKind.ATTN_OUT: "blocks.{layer}.hook_attn_out",
    HookKind.MLP_OUT: "blocks.{layer}.hook_mlp_out",
    HookKind.ATTN_PATTERN: "blocks.{layer}.attn.hook_pattern",
}

_DTYPES = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
}


def parse_dtype(dtype: str | torch.dtype | None) -> torch.dtype | None:
    if dtype is None or isinstance(dtype, torch.dtype):
        return dtype
    try:
        return _DTYPES[dtype]
    except KeyError:
        raise ValueError(f"Unknown dtype {dtype!r}; use one of {sorted(_DTYPES)}") from None


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def weights_fingerprint(model: torch.nn.Module) -> str:
    """A cheap, stable fingerprint of a model's weights.

    Hashes every parameter's name, shape and dtype plus a strided sample of its
    values. Full hashing of a 1B model would take seconds on every load; this
    still changes for any real fine-tune or checkpoint swap.
    """
    h = hashlib.sha256()
    with torch.no_grad():
        for name, p in sorted(model.named_parameters(), key=lambda kv: kv[0]):
            h.update(name.encode())
            h.update(str(tuple(p.shape)).encode())
            h.update(str(p.dtype).encode())
            flat = p.detach().reshape(-1)
            step = max(1, flat.numel() // 256)
            sample = flat[::step][:256].float().cpu().numpy()
            h.update(sample.tobytes())
            h.update(repr(float(flat.float().sum().item())).encode())
    return h.hexdigest()[:16]


class TransformerBridgeAdapter(ModelAdapter):
    backend = "tl_bridge"

    def __init__(self, bridge: Any, name: str):
        self.bridge = bridge
        self._name = name
        self.bridge.eval()
        cfg = bridge.cfg
        self._n_layers = int(cfg.n_layers)
        self._hook_points = [
            hp for hp in all_hook_points(self._n_layers) if self._bridge_name(hp) in bridge.hook_dict
        ]
        model = bridge.original_model
        try:
            param = next(model.parameters())
            device, dtype = str(param.device), str(param.dtype).replace("torch.", "")
        except StopIteration:  # pragma: no cover - models always have parameters
            device, dtype = "cpu", "float32"
        self._info = ModelInfo(
            name=name,
            backend=self.backend,
            architecture=type(model).__name__,
            n_layers=self._n_layers,
            d_model=int(cfg.d_model),
            n_heads=int(cfg.n_heads),
            d_vocab=int(cfg.d_vocab),
            n_ctx=int(getattr(cfg, "n_ctx", 0) or 0),
            dtype=dtype,
            device=device,
            n_params=sum(p.numel() for p in model.parameters()),
            fingerprint=weights_fingerprint(model),
            extra={"prepend_bos": bool(getattr(cfg, "default_prepend_bos", True))},
        )

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(
        cls,
        model_name: str,
        *,
        device: str | None = None,
        dtype: str | torch.dtype | None = None,
        revision: str | None = None,
        hf_model: Any = None,
        tokenizer: Any = None,
    ) -> TransformerBridgeAdapter:
        """Load a model through ``TransformerBridge.boot_transformers``.

        Pass ``hf_model`` and ``tokenizer`` to wrap an already-built Hugging
        Face model (used by tests, and for local fine-tunes).
        """
        from transformer_lens.model_bridge import TransformerBridge

        device = device or default_device()
        kwargs: dict[str, Any] = {"device": device}
        torch_dtype = parse_dtype(dtype)
        if torch_dtype is not None:
            kwargs["dtype"] = torch_dtype
        if revision is not None:
            kwargs["revision"] = revision
        if hf_model is not None:
            kwargs["hf_model"] = hf_model.to(device=device, dtype=torch_dtype or hf_model.dtype)
        if tokenizer is not None:
            kwargs["tokenizer"] = tokenizer
        bridge = TransformerBridge.boot_transformers(model_name, **kwargs)
        return cls(bridge, model_name)

    # --------------------------------------------------------------- interface
    @property
    def info(self) -> ModelInfo:
        return self._info

    def hook_points(self) -> list[HookPoint]:
        return list(self._hook_points)

    @staticmethod
    def _bridge_name(hp: HookPoint) -> str:
        return _BRIDGE_NAMES[hp.kind].format(layer=hp.layer)

    @property
    def pad_token_id(self) -> int:
        tok = self.bridge.tokenizer
        for tid in (tok.pad_token_id, tok.eos_token_id, 0):
            if tid is not None:
                return int(tid)
        return 0  # pragma: no cover

    def tokenize(self, text: str, max_tokens: int | None = None) -> Tokenized:
        ids = self.bridge.to_tokens(text)[0].tolist()
        truncated = False
        if max_tokens is not None and len(ids) > max_tokens:
            ids, truncated = ids[:max_tokens], True
        return Tokenized(text=text, token_ids=ids, str_tokens=self.decode(ids), truncated=truncated)

    def decode(self, token_ids: list[int]) -> list[str]:
        tok = self.bridge.tokenizer
        return [tok.decode([int(t)]) for t in token_ids]

    def run_with_capture(
        self,
        tokens: torch.Tensor,
        hooks: list[HookPoint],
        on_activation: CaptureFn,
        interventions: Mapping[HookPoint, InterventionFn] | None = None,
    ) -> torch.Tensor:
        interventions = dict(interventions or {})
        unknown = [hp for hp in [*hooks, *interventions] if hp not in self._hook_points]
        if unknown:
            raise ValueError(f"{self.backend} cannot hook {[str(h) for h in unknown]}")

        fwd_hooks = []
        for hp in sorted(set(hooks) | set(interventions)):
            fwd_hooks.append((self._bridge_name(hp), self._make_hook(hp, hp in hooks,
                                                                     interventions.get(hp),
                                                                     on_activation)))
        tokens = tokens.to(self.info.device)
        grad_ctx = torch.inference_mode() if not interventions else torch.no_grad()
        with grad_ctx:
            return self.bridge.run_with_hooks(tokens, fwd_hooks=fwd_hooks, return_type="logits")

    @staticmethod
    def _make_hook(
        hp: HookPoint, capture: bool, intervene: InterventionFn | None, on_activation: CaptureFn
    ):
        def hook(act: torch.Tensor, hook: Any = None) -> torch.Tensor:
            if intervene is not None:
                act = intervene(act)
            if capture:
                on_activation(hp, act.detach())
            return act

        return hook

    def unembed(self, resid: torch.Tensor) -> torch.Tensor:
        with torch.inference_mode():
            resid = resid.to(device=self.info.device, dtype=getattr(torch, self.info.dtype))
            return self.bridge.unembed(self.bridge.ln_final(resid))

    def close(self) -> None:
        self.bridge = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
