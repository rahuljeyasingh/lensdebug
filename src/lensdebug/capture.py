"""Capture engine: run prompts through a model and stream activations to disk.

Nothing large stays on the GPU. Each hook copies its activation to the CPU as
the forward pass reaches it, the prompt (or batch) is written to the store, and
the next one starts, so VRAM use does not grow with the size of the prompt set.

By default every prompt runs on its own. That makes stored values identical to
a live single-prompt run of the same text: in bf16 a prompt's activations
otherwise shift slightly with the batch it shares (batch shape changes which
matmul kernels run and how they round; up to ~5% relative in Gemma 3 1B's deep
layers). With ``batch_prompts=True`` prompts are grouped by length under a
``max_batch_tokens`` budget and right-padded (exact for causal models in
float32), which is about 10x faster on a small GPU.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import torch

from .adapters.base import ModelAdapter, Tokenized
from .hooks import HookKind, HookPoint, resolve_hooks
from .store import ActivationStore

ProgressFn = Callable[[int, int], None]


@dataclass
class CaptureConfig:
    hooks: str | list[str] | None = "all"
    max_tokens: int = 256
    batch_prompts: bool = False  # True: faster, but bf16 values depend a little on the batch
    max_batch_tokens: int = 512  # token budget per batch when batch_prompts is True
    store_dtype: str = "float32"
    topk: int = 10
    name: str | None = None
    meta: dict = field(default_factory=dict)


@dataclass
class CaptureResult:
    run_id: str
    n_prompts: int
    n_tokens: int
    n_hooks: int
    seconds: float
    peak_vram_bytes: int | None
    disk_bytes: int

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def make_batches(lengths: Sequence[int], max_batch_tokens: int) -> list[list[int]]:
    """Group prompt indices into batches, shortest first, so that
    ``batch_size * longest_in_batch <= max_batch_tokens`` (one prompt minimum)."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    batches: list[list[int]] = []
    current: list[int] = []
    for i in order:
        longest = max([lengths[j] for j in current] + [lengths[i]])
        if current and (len(current) + 1) * longest > max_batch_tokens:
            batches.append(current)
            current = []
        current.append(i)
    if current:
        batches.append(current)
    return batches


def plan_batches(lengths: Sequence[int], cfg: CaptureConfig) -> list[list[int]]:
    """The batches a capture with ``cfg`` runs, in order: one prompt each unless
    ``cfg.batch_prompts``."""
    if not cfg.batch_prompts:
        return [[i] for i in range(len(lengths))]
    return make_batches(lengths, cfg.max_batch_tokens)


def pad_batch(seqs: list[list[int]], pad_id: int) -> torch.Tensor:
    longest = max(len(s) for s in seqs)
    out = torch.full((len(seqs), longest), pad_id, dtype=torch.long)
    for row, s in enumerate(seqs):
        out[row, : len(s)] = torch.tensor(s, dtype=torch.long)
    return out


class CaptureEngine:
    def __init__(self, adapter: ModelAdapter, store: ActivationStore):
        self.adapter = adapter
        self.store = store

    def tokenize(self, prompts: Sequence[str], max_tokens: int) -> list[Tokenized]:
        toks = [self.adapter.tokenize(p, max_tokens=max_tokens) for p in prompts]
        empty = [i for i, t in enumerate(toks) if len(t) == 0]
        if empty:
            raise ValueError(f"Prompts {empty} tokenize to zero tokens")
        return toks

    def capture(
        self,
        prompts: Sequence[str],
        config: CaptureConfig | None = None,
        on_progress: ProgressFn | None = None,
    ) -> CaptureResult:
        cfg = config or CaptureConfig()
        info = self.adapter.info
        hooks = resolve_hooks(cfg.hooks, info.n_layers)
        supported = set(self.adapter.hook_points())
        missing = [h.name for h in hooks if h not in supported]
        if missing:
            raise ValueError(f"Backend {info.backend} cannot capture {missing}")

        toks = self.tokenize(prompts, cfg.max_tokens)
        max_len = max(len(t) for t in toks)
        run_id = self.store.create_run(
            model_info=info.to_dict(),
            hooks=hooks,
            prompts=[t.__dict__ for t in toks],
            store_dtype=cfg.store_dtype,
            name=cfg.name,
            meta={"max_tokens": cfg.max_tokens, "batch_prompts": cfg.batch_prompts,
                  "max_batch_tokens": cfg.max_batch_tokens, **cfg.meta},
            topk=min(cfg.topk, info.d_vocab),
        )

        cuda = info.device.startswith("cuda") and torch.cuda.is_available()
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        batches = plan_batches([len(t) for t in toks], cfg)
        done = 0
        try:
            for batch in batches:
                self._capture_batch(run_id, batch, toks, hooks, max_len, cfg)
                done += len(batch)
                if on_progress:
                    on_progress(done, len(toks))
        except BaseException as exc:
            self.store.finish_run(run_id, status="failed", meta={"error": repr(exc)})
            raise
        seconds = time.perf_counter() - t0
        peak = torch.cuda.max_memory_allocated() if cuda else None
        self.store.finish_run(
            run_id, meta={"seconds": seconds, "peak_vram_bytes": peak, "n_batches": len(batches)}
        )
        run = self.store.get_run(run_id)
        return CaptureResult(
            run_id=run_id, n_prompts=run.n_prompts, n_tokens=run.n_tokens, n_hooks=len(hooks),
            seconds=seconds, peak_vram_bytes=peak, disk_bytes=self.store.disk_bytes(run_id),
        )

    def _capture_batch(
        self,
        run_id: str,
        batch: list[int],
        toks: list[Tokenized],
        hooks: list[HookPoint],
        max_len: int,
        cfg: CaptureConfig,
    ) -> None:
        lengths = [len(toks[i]) for i in batch]
        tokens = pad_batch([toks[i].token_ids for i in batch], self.adapter.pad_token_id)
        np_dtype = np.dtype(cfg.store_dtype)
        buffers: dict[str, np.ndarray] = {}

        def on_activation(hp: HookPoint, act: torch.Tensor) -> None:
            # Unpad on the device, then copy only real tokens to the CPU.
            if hp.kind is HookKind.ATTN_PATTERN:
                rows = []
                for b, n in enumerate(lengths):
                    pat = act[b, :, :n, :n].transpose(0, 1)  # [q, head, k]
                    pat = torch.nn.functional.pad(pat, (0, max_len - n))
                    rows.append(pat)
                out = torch.cat(rows, dim=0)
            else:
                out = torch.cat([act[b, :n] for b, n in enumerate(lengths)], dim=0)
            buffers[hp.name] = out.to("cpu", torch.float32).numpy().astype(np_dtype, copy=False)

        logits = self.adapter.run_with_capture(tokens, hooks, on_activation)
        topk = None
        if cfg.topk:
            real = torch.cat([logits[b, :n] for b, n in enumerate(lengths)], dim=0)
            vals, ids = torch.topk(real.float(), k=min(cfg.topk, real.shape[-1]), dim=-1)
            topk = (ids.cpu().numpy(), vals.cpu().numpy())
        del logits
        flat_tokens = np.concatenate([np.asarray(toks[i].token_ids) for i in batch])
        self.store.append_batch(run_id, batch, flat_tokens, buffers, topk=topk)
