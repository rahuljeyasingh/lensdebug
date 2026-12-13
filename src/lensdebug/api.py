"""HTTP API over a :class:`Session`. The web UI and the Python SDK both use it."""

from __future__ import annotations

import io
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Any, Literal

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Query, Response
from pydantic import BaseModel, Field

from . import __version__
from .capture import CaptureConfig
from .hooks import HookPoint
from .session import NoModelLoaded, Session

NPY_MEDIA_TYPE = "application/x-npy"


# ------------------------------------------------------------------- schemas
class LoadModelRequest(BaseModel):
    name: str
    backend: str = "tl_bridge"
    device: str | None = None
    dtype: str | None = None
    revision: str | None = None


class TokenizeRequest(BaseModel):
    text: str
    max_tokens: int | None = 256


class ForwardRequest(BaseModel):
    text: str
    max_tokens: int = 256
    topk: int = Field(10, ge=1, le=100)


class CaptureRequest(BaseModel):
    prompts: list[str] = Field(min_length=1)
    hooks: str | list[str] | None = "all"
    max_tokens: int = Field(256, ge=1)
    batch_prompts: bool = False
    max_batch_tokens: int = Field(512, ge=1)
    store_dtype: Literal["float32", "float16"] = "float32"
    topk: int = Field(10, ge=0, le=100)
    name: str | None = None
    meta: dict[str, Any] = Field(default_factory=dict)


class Job(BaseModel):
    id: str
    kind: str
    status: Literal["queued", "running", "complete", "failed"] = "queued"
    progress: float = 0.0
    result: dict[str, Any] | None = None
    error: str | None = None
    created: float = Field(default_factory=time.time)


# -------------------------------------------------------------------- jobs
class JobRunner:
    """Background jobs on one worker thread, since there is one GPU."""

    def __init__(self) -> None:
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lensdebug-job")
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def submit(self, kind: str, fn) -> Job:
        job = Job(id=uuid.uuid4().hex[:12], kind=kind)
        with self._lock:
            self._jobs[job.id] = job

        def progress(done: int, total: int) -> None:
            job.progress = done / max(total, 1)

        def run() -> None:
            job.status = "running"
            try:
                job.result = fn(progress)
                job.progress = 1.0
                job.status = "complete"
            except Exception as exc:  # noqa: BLE001 - reported to the client
                job.status = "failed"
                job.error = f"{type(exc).__name__}: {exc}"
                traceback.print_exc()

        self._pool.submit(run)
        return job

    def get(self, job_id: str) -> Job:
        try:
            return self._jobs[job_id]
        except KeyError:
            raise HTTPException(404, f"No job {job_id!r}") from None

    def list(self) -> list[Job]:
        return sorted(self._jobs.values(), key=lambda j: j.created, reverse=True)

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)


# --------------------------------------------------------------------- app
def create_app(session: Session) -> FastAPI:
    jobs = JobRunner()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        jobs.shutdown()

    app = FastAPI(title="lensdebug engine", version=__version__, lifespan=lifespan)
    app.state.session = session
    app.state.jobs = jobs

    def adapter():
        try:
            return session.adapter
        except NoModelLoaded as exc:
            raise HTTPException(409, str(exc)) from None

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "version": __version__,
            "model_loaded": session.loaded,
            "cuda": torch.cuda.is_available(),
        }

    # ---- model
    @app.get("/model")
    def get_model() -> dict:
        return adapter().info.to_dict()

    @app.post("/model")
    def load_model(req: LoadModelRequest) -> dict:
        kwargs = {k: v for k, v in req.model_dump().items() if k not in ("name", "backend")
                  and v is not None}
        try:
            return session.load(req.name, backend=req.backend, **kwargs).info.to_dict()
        except (ValueError, NotImplementedError, OSError) as exc:
            raise HTTPException(400, str(exc)) from None

    @app.delete("/model")
    def unload_model() -> dict:
        session.unload()
        return {"unloaded": True}

    @app.get("/model/hooks")
    def list_hooks() -> list[str]:
        return [h.name for h in adapter().hook_points()]

    @app.post("/tokenize")
    def tokenize(req: TokenizeRequest) -> dict:
        t = adapter().tokenize(req.text, max_tokens=req.max_tokens)
        return t.__dict__

    @app.post("/forward")
    def forward(req: ForwardRequest) -> dict:
        """Top-k next-token predictions at every position, without storing anything."""

        def run(ad):
            t = ad.tokenize(req.text, max_tokens=req.max_tokens)
            logits = ad.run_with_capture(torch.tensor([t.token_ids]), [], lambda *_: None)
            vals, ids = torch.topk(logits[0].float(), k=min(req.topk, logits.shape[-1]), dim=-1)
            probs = torch.softmax(logits[0].float(), dim=-1).gather(-1, ids)
            return t, ids.cpu().tolist(), vals.cpu().tolist(), probs.cpu().tolist()

        adapter()
        t, ids, vals, probs = session.run_locked(run)
        ad = session.adapter
        return {
            "tokens": t.str_tokens,
            "token_ids": t.token_ids,
            "predictions": [
                [{"token": ad.decode([i])[0], "id": i, "logit": v, "prob": p}
                 for i, v, p in zip(row_i, row_v, row_p)]
                for row_i, row_v, row_p in zip(ids, vals, probs)
            ],
        }

    # ---- capture
    @app.post("/captures")
    def start_capture(req: CaptureRequest, wait: bool = False) -> dict:
        adapter()
        cfg = CaptureConfig(**req.model_dump(exclude={"prompts"}))
        if wait:
            try:
                return session.capture(req.prompts, cfg).to_dict()
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from None
        job = jobs.submit("capture",
                          lambda progress: session.capture(req.prompts, cfg, progress).to_dict())
        return job.model_dump()

    @app.get("/jobs")
    def list_jobs() -> list[dict]:
        return [j.model_dump() for j in jobs.list()]

    @app.get("/jobs/{job_id}")
    def get_job(job_id: str) -> dict:
        return jobs.get(job_id).model_dump()

    # ---- runs
    def run_or_404(run_id: str):
        try:
            return session.store.get_run(run_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from None

    @app.get("/runs")
    def list_runs() -> list[dict]:
        return [r.to_dict() for r in session.store.list_runs()]

    @app.get("/runs/{run_id}")
    def get_run(run_id: str) -> dict:
        return run_or_404(run_id).to_dict()

    @app.delete("/runs/{run_id}")
    def delete_run(run_id: str) -> dict:
        run_or_404(run_id)
        session.store.delete_run(run_id)
        return {"deleted": run_id}

    @app.get("/runs/{run_id}/prompts")
    def list_prompts(run_id: str) -> list[dict]:
        run_or_404(run_id)
        return [p.to_dict() for p in session.store.prompts(run_id)]

    @app.get("/runs/{run_id}/prompts/{idx}")
    def get_prompt(run_id: str, idx: int) -> dict:
        try:
            return session.store.prompt(run_id, idx).to_dict()
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from None

    @app.get("/runs/{run_id}/prompts/{idx}/topk")
    def get_topk(run_id: str, idx: int) -> dict:
        try:
            ids, logits = session.store.topk(run_id, idx)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from None
        return {"ids": ids.tolist(), "logits": logits.tolist()}

    @app.get("/runs/{run_id}/prompts/{idx}/activations/{hook}")
    def get_activations(
        run_id: str, idx: int, hook: str, format: Literal["npy", "json"] = Query("npy")
    ):
        try:
            hp = HookPoint.parse(hook)
            arr = session.store.activations(run_id, hp, idx)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from None
        if format == "json":
            return {"hook": hp.name, "shape": list(arr.shape), "data": arr.tolist()}
        buf = io.BytesIO()
        np.save(buf, arr, allow_pickle=False)
        return Response(buf.getvalue(), media_type=NPY_MEDIA_TYPE)

    return app
