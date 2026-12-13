"""On-disk activation store: Zarr arrays for tensors, SQLite for the index.

Layout under ``root``::

    index.sqlite              models, capture runs and prompts
    runs/<run_id>.zarr/       one Zarr group per capture run
        tokens                int32  [n_tokens]
        topk_ids, topk_logits        [n_tokens, k]   final next-token predictions
        L<layer>.<kind>              one array per hook point

Every array is token-major: the tokens of all prompts in a run are laid end to
end, and prompt ``i`` owns rows ``tok_start .. tok_start + n_tokens``. Residual
kinds are ``[n_tokens, d_model]``. Attention patterns are
``[n_tokens, n_heads, max_len]``: one row per query token, keys padded with
zeros to the longest prompt in the run.

Activation arrays are chunked every 64 tokens, so reading one prompt
decompresses little more than that prompt, and chunks are packed into shards
of 2048 tokens, so a run of thousands of prompts stays at a few files per hook.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import threading
import time
import uuid
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import zarr
from zarr.codecs import ZstdCodec

from .hooks import HookKind, HookPoint

SCHEMA = """
CREATE TABLE IF NOT EXISTS models (
    fingerprint TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    backend TEXT NOT NULL,
    info_json TEXT NOT NULL,
    created REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    name TEXT,
    model_fingerprint TEXT NOT NULL REFERENCES models(fingerprint),
    model_name TEXT NOT NULL,
    hooks_json TEXT NOT NULL,
    store_dtype TEXT NOT NULL,
    max_len INTEGER NOT NULL,
    n_prompts INTEGER NOT NULL,
    n_tokens INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL,
    created REAL NOT NULL,
    finished REAL,
    meta_json TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS prompts (
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    idx INTEGER NOT NULL,
    text TEXT NOT NULL,
    n_tokens INTEGER NOT NULL,
    tok_start INTEGER,
    token_ids_json TEXT NOT NULL,
    str_tokens_json TEXT NOT NULL,
    truncated INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (run_id, idx)
);
"""

CHUNK_TOKENS = 64  # read granularity along the token axis
SHARD_TOKENS = 2048  # chunks per file = SHARD_TOKENS / CHUNK_TOKENS
STORE_DTYPES = ("float32", "float16")


@dataclass
class RunRecord:
    id: str
    name: str | None
    model_fingerprint: str
    model_name: str
    hooks: list[str]
    store_dtype: str
    max_len: int
    n_prompts: int
    n_tokens: int
    status: str
    created: float
    finished: float | None
    meta: dict

    def to_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class PromptRecord:
    idx: int
    text: str
    n_tokens: int
    tok_start: int | None
    token_ids: list[int]
    str_tokens: list[str]
    truncated: bool

    def to_dict(self) -> dict:
        return dict(self.__dict__)


class ActivationStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        (self.root / "runs").mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(self.root / "index.sqlite", check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.execute("PRAGMA journal_mode = WAL")
        self._db.executescript(SCHEMA)
        self._db.commit()
        self._groups: dict[str, zarr.Group] = {}  # runs being written
        self._read_groups: dict[str, zarr.Group] = {}
        self._read_arrays: dict[tuple[str, str], zarr.Array] = {}

    # ----------------------------------------------------------------- models
    def register_model(self, info: dict[str, Any]) -> None:
        with self._lock:
            self._db.execute(
                "INSERT OR IGNORE INTO models (fingerprint, name, backend, info_json, created)"
                " VALUES (?, ?, ?, ?, ?)",
                (info["fingerprint"], info["name"], info["backend"], json.dumps(info), time.time()),
            )
            self._db.commit()

    def model_info(self, fingerprint: str) -> dict | None:
        row = self._db.execute(
            "SELECT info_json FROM models WHERE fingerprint = ?", (fingerprint,)
        ).fetchone()
        return json.loads(row["info_json"]) if row else None

    # ------------------------------------------------------------------- runs
    def create_run(
        self,
        *,
        model_info: dict[str, Any],
        hooks: list[HookPoint],
        prompts: list[dict[str, Any]],
        store_dtype: str = "float32",
        name: str | None = None,
        meta: dict | None = None,
        topk: int = 10,
    ) -> str:
        """Create a run and its empty arrays. ``prompts`` items need ``text``,
        ``token_ids``, ``str_tokens`` and optionally ``truncated``."""
        if store_dtype not in STORE_DTYPES:
            raise ValueError(f"store_dtype must be one of {STORE_DTYPES}")
        self.register_model(model_info)
        run_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        max_len = max((len(p["token_ids"]) for p in prompts), default=0)
        d_model, n_heads = model_info["d_model"], model_info["n_heads"]

        group = zarr.open_group(self._run_path(run_id), mode="w")
        group.attrs.update({"run_id": run_id, "model": model_info["name"]})
        comp = ZstdCodec(level=3)
        group.create_array("tokens", shape=(0,), chunks=(SHARD_TOKENS,), dtype="int32",
                           compressors=comp)
        if topk:
            group.create_array("topk_ids", shape=(0, topk), chunks=(SHARD_TOKENS // 4, topk),
                               dtype="int32", compressors=comp)
            group.create_array("topk_logits", shape=(0, topk), chunks=(SHARD_TOKENS // 4, topk),
                               dtype="float32", compressors=comp)
        for hp in hooks:
            inner = (n_heads, max(max_len, 1)) if hp.kind is HookKind.ATTN_PATTERN else (d_model,)
            group.create_array(hp.name, shape=(0, *inner), chunks=(CHUNK_TOKENS, *inner),
                               shards=(SHARD_TOKENS, *inner), dtype=store_dtype,
                               compressors=comp)
        self._groups[run_id] = group

        with self._lock:
            self._db.execute(
                "INSERT INTO runs (id, name, model_fingerprint, model_name, hooks_json,"
                " store_dtype, max_len, n_prompts, status, created, meta_json)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'running', ?, ?)",
                (run_id, name, model_info["fingerprint"], model_info["name"],
                 json.dumps([h.name for h in hooks]), store_dtype, max_len, len(prompts),
                 time.time(), json.dumps(meta or {})),
            )
            self._db.executemany(
                "INSERT INTO prompts (run_id, idx, text, n_tokens, token_ids_json,"
                " str_tokens_json, truncated) VALUES (?, ?, ?, ?, ?, ?, ?)",
                [(run_id, i, p["text"], len(p["token_ids"]), json.dumps(p["token_ids"]),
                  json.dumps(p["str_tokens"]), int(p.get("truncated", False)))
                 for i, p in enumerate(prompts)],
            )
            self._db.commit()
        return run_id

    def append_batch(
        self,
        run_id: str,
        prompt_indices: list[int],
        tokens: np.ndarray,
        activations: dict[str, np.ndarray],
        topk: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> None:
        """Append a batch of prompts (already unpadded and concatenated along
        the token axis) to every array of the run. Batches may arrive in any prompt order."""
        group = self._group(run_id, mode="a")
        start = group["tokens"].shape[0]
        lengths = self._lengths(run_id, prompt_indices)
        if sum(lengths) != tokens.shape[0]:
            raise ValueError("token count does not match the prompts' lengths")
        group["tokens"].append(tokens.astype(np.int32), axis=0)
        if topk is not None and "topk_ids" in group:
            group["topk_ids"].append(topk[0].astype(np.int32), axis=0)
            group["topk_logits"].append(topk[1].astype(np.float32), axis=0)
        for name, arr in activations.items():
            target = group[name]
            target.append(arr.astype(target.dtype, copy=False), axis=0)
        with self._lock:
            offset = start
            for idx, n in zip(prompt_indices, lengths):
                self._db.execute("UPDATE prompts SET tok_start = ? WHERE run_id = ? AND idx = ?",
                                 (offset, run_id, idx))
                offset += n
            self._db.execute("UPDATE runs SET n_tokens = ? WHERE id = ?", (offset, run_id))
            self._db.commit()

    def finish_run(self, run_id: str, status: str = "complete", meta: dict | None = None) -> None:
        with self._lock:
            if meta:
                old = self.get_run(run_id).meta
                old.update(meta)
                self._db.execute("UPDATE runs SET meta_json = ? WHERE id = ?",
                                 (json.dumps(old), run_id))
            self._db.execute("UPDATE runs SET status = ?, finished = ? WHERE id = ?",
                             (status, time.time(), run_id))
            self._db.commit()
        self._groups.pop(run_id, None)

    def delete_run(self, run_id: str) -> None:
        with self._lock:
            self._db.execute("DELETE FROM prompts WHERE run_id = ?", (run_id,))
            self._db.execute("DELETE FROM runs WHERE id = ?", (run_id,))
            self._db.commit()
        self._groups.pop(run_id, None)
        self._read_groups.pop(run_id, None)
        self._read_arrays = {k: v for k, v in self._read_arrays.items() if k[0] != run_id}
        shutil.rmtree(self._run_path(run_id), ignore_errors=True)

    def list_runs(self) -> list[RunRecord]:
        rows = self._db.execute("SELECT * FROM runs ORDER BY created DESC").fetchall()
        return [self._run_from_row(r) for r in rows]

    def get_run(self, run_id: str) -> RunRecord:
        row = self._db.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(f"No run {run_id!r}")
        return self._run_from_row(row)

    # ---------------------------------------------------------------- prompts
    def prompts(self, run_id: str) -> list[PromptRecord]:
        rows = self._db.execute(
            "SELECT * FROM prompts WHERE run_id = ? ORDER BY idx", (run_id,)
        ).fetchall()
        return [self._prompt_from_row(r) for r in rows]

    def prompt(self, run_id: str, idx: int) -> PromptRecord:
        row = self._db.execute(
            "SELECT * FROM prompts WHERE run_id = ? AND idx = ?", (run_id, idx)
        ).fetchone()
        if row is None:
            raise KeyError(f"Run {run_id!r} has no prompt {idx}")
        return self._prompt_from_row(row)

    # ------------------------------------------------------------ activations
    def activations(self, run_id: str, hook: str | HookPoint, idx: int) -> np.ndarray:
        """Activations of one hook point for one prompt.

        Residual kinds return ``[n_tokens, d_model]``; attention patterns
        return ``[n_heads, n_tokens, n_tokens]`` (query, key)."""
        hp = hook if isinstance(hook, HookPoint) else HookPoint.parse(hook)
        p = self.prompt(run_id, idx)
        if p.tok_start is None:
            raise KeyError(f"Prompt {idx} of run {run_id!r} was not captured")
        data = self._array(run_id, hp.name)[p.tok_start : p.tok_start + p.n_tokens]
        if hp.kind is HookKind.ATTN_PATTERN:
            data = np.ascontiguousarray(data[:, :, : p.n_tokens].transpose(1, 0, 2))
        return data

    def layer_stack(self, run_id: str, kind: str | HookKind, idx: int) -> np.ndarray:
        """One kind at every captured layer for a prompt, stacked: [layer, ...]."""
        kind = HookKind(kind)
        hooks = sorted(
            (HookPoint.parse(h) for h in self.get_run(run_id).hooks),
        )
        return np.stack([self.activations(run_id, h, idx) for h in hooks if h.kind is kind])

    def topk(self, run_id: str, idx: int) -> tuple[np.ndarray, np.ndarray]:
        p = self.prompt(run_id, idx)
        sl = slice(p.tok_start, p.tok_start + p.n_tokens)
        return self._array(run_id, "topk_ids")[sl], self._array(run_id, "topk_logits")[sl]

    def iter_prompt_activations(
        self, run_id: str, hook: str | HookPoint, indices: Iterable[int] | None = None
    ):
        run = self.get_run(run_id)
        for i in indices if indices is not None else range(run.n_prompts):
            yield i, self.activations(run_id, hook, i)

    def disk_bytes(self, run_id: str) -> int:
        return sum(f.stat().st_size for f in self._run_path(run_id).rglob("*") if f.is_file())

    # ---------------------------------------------------------------- helpers
    def close(self) -> None:
        self._db.close()

    def _run_path(self, run_id: str) -> Path:
        return self.root / "runs" / f"{run_id}.zarr"

    def _group(self, run_id: str, mode: str = "r") -> zarr.Group:
        if mode == "a" and run_id in self._groups:
            return self._groups[run_id]
        if mode == "r" and run_id in self._read_groups:
            return self._read_groups[run_id]
        path = self._run_path(run_id)
        if not path.exists():
            raise KeyError(f"No run {run_id!r}")
        group = zarr.open_group(path, mode=mode)
        # Only finished runs are immutable, so only they are cached for reading.
        if mode == "r" and self.get_run(run_id).status != "running":
            self._read_groups[run_id] = group
        return group

    def _array(self, run_id: str, name: str) -> zarr.Array:
        """An array of a run, opened once per store for finished runs."""
        key = (run_id, name)
        if key in self._read_arrays:
            return self._read_arrays[key]
        group = self._group(run_id)
        if name not in group:
            raise KeyError(f"Run {run_id!r} did not capture {name}")
        arr = group[name]
        if run_id in self._read_groups:  # the run is finished, so the array is final
            self._read_arrays[key] = arr
        return arr

    def _lengths(self, run_id: str, indices: list[int]) -> list[int]:
        return [self.prompt(run_id, i).n_tokens for i in indices]

    @staticmethod
    def _run_from_row(r: sqlite3.Row) -> RunRecord:
        return RunRecord(
            id=r["id"], name=r["name"], model_fingerprint=r["model_fingerprint"],
            model_name=r["model_name"], hooks=json.loads(r["hooks_json"]),
            store_dtype=r["store_dtype"], max_len=r["max_len"], n_prompts=r["n_prompts"],
            n_tokens=r["n_tokens"], status=r["status"], created=r["created"],
            finished=r["finished"], meta=json.loads(r["meta_json"]),
        )

    @staticmethod
    def _prompt_from_row(r: sqlite3.Row) -> PromptRecord:
        return PromptRecord(
            idx=r["idx"], text=r["text"], n_tokens=r["n_tokens"], tok_start=r["tok_start"],
            token_ids=json.loads(r["token_ids_json"]),
            str_tokens=json.loads(r["str_tokens_json"]), truncated=bool(r["truncated"]),
        )
