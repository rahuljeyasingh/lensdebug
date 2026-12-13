"""Session manager: owns the store and the one model allowed on the GPU."""

from __future__ import annotations

import gc
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from .adapters import ModelAdapter, load_model
from .capture import CaptureConfig, CaptureEngine, CaptureResult, ProgressFn
from .store import ActivationStore


class NoModelLoaded(RuntimeError):
    pass


class Session:
    """One model at a time, plus a store. Thread-safe: GPU work is serialised."""

    def __init__(self, store_root: str | Path = "./lensdebug-store"):
        self.store = ActivationStore(store_root)
        self._adapter: ModelAdapter | None = None
        self._load_kwargs: dict[str, Any] = {}
        self._gpu = threading.Lock()

    @property
    def adapter(self) -> ModelAdapter:
        if self._adapter is None:
            raise NoModelLoaded("No model is loaded; call load() first")
        return self._adapter

    @property
    def loaded(self) -> bool:
        return self._adapter is not None

    def load(self, model_name: str, backend: str = "tl_bridge", **kwargs: Any) -> ModelAdapter:
        """Load a model, unloading the current one first so only one is ever resident."""
        with self._gpu:
            self._unload_locked()
            self._adapter = load_model(model_name, backend=backend, **kwargs)
            self._load_kwargs = {"model_name": model_name, "backend": backend, **kwargs}
            self.store.register_model(self._adapter.info.to_dict())
            return self._adapter

    def attach(self, adapter: ModelAdapter) -> ModelAdapter:
        """Use an adapter built elsewhere (tests, notebooks)."""
        with self._gpu:
            self._unload_locked()
            self._adapter = adapter
            self.store.register_model(adapter.info.to_dict())
            return adapter

    def unload(self) -> None:
        with self._gpu:
            self._unload_locked()

    def _unload_locked(self) -> None:
        if self._adapter is not None:
            self._adapter.close()
            self._adapter = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def capture(
        self,
        prompts: Sequence[str],
        config: CaptureConfig | None = None,
        on_progress: ProgressFn | None = None,
    ) -> CaptureResult:
        with self._gpu:
            return CaptureEngine(self.adapter, self.store).capture(prompts, config, on_progress)

    def run_locked(self, fn, *args, **kwargs):
        """Run ``fn(adapter, ...)`` while holding the GPU."""
        with self._gpu:
            return fn(self.adapter, *args, **kwargs)

    def close(self) -> None:
        self.unload()
        self.store.close()
