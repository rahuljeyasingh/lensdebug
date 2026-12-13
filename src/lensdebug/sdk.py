"""Python SDK: a thin client for the engine's HTTP API.

Notebooks and the web UI read the same store through the same API, so a
result found in one is visible in the other::

    from lensdebug import Client
    c = Client("http://127.0.0.1:8765")
    c.load_model("google/gemma-3-1b-it", dtype="bf16")
    run = c.capture(["How do I bake bread?"], hooks=["resid_post"])
    resid = c.activations(run["run_id"], 0, "L12.resid_post")   # numpy [tokens, d_model]
"""

from __future__ import annotations

import io
import time
from typing import Any, Self

import httpx
import numpy as np


class EngineError(RuntimeError):
    pass


class Client:
    def __init__(self, base_url: str = "http://127.0.0.1:8765", timeout: float = 600.0,
                 http: httpx.Client | None = None):
        """``http`` lets you pass a ready client, e.g. FastAPI's TestClient in tests."""
        self._http = http or httpx.Client(base_url=base_url, timeout=timeout)

    # ------------------------------------------------------------- plumbing
    def _req(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        r = self._http.request(method, path, **kwargs)
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail", r.text)
            except ValueError:
                detail = r.text
            raise EngineError(f"{method} {path} -> {r.status_code}: {detail}")
        return r

    def _json(self, method: str, path: str, **kwargs: Any) -> Any:
        return self._req(method, path, **kwargs).json()

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ---------------------------------------------------------------- model
    def health(self) -> dict:
        return self._json("GET", "/health")

    def load_model(self, name: str, backend: str = "tl_bridge", *, device: str | None = None,
                   dtype: str | None = None, revision: str | None = None) -> dict:
        body = {"name": name, "backend": backend, "device": device, "dtype": dtype,
                "revision": revision}
        return self._json("POST", "/model", json=body)

    def unload_model(self) -> dict:
        return self._json("DELETE", "/model")

    def model(self) -> dict:
        return self._json("GET", "/model")

    def hooks(self) -> list[str]:
        return self._json("GET", "/model/hooks")

    def tokenize(self, text: str, max_tokens: int | None = 256) -> dict:
        return self._json("POST", "/tokenize", json={"text": text, "max_tokens": max_tokens})

    def forward(self, text: str, topk: int = 10, max_tokens: int = 256) -> dict:
        return self._json("POST", "/forward",
                          json={"text": text, "topk": topk, "max_tokens": max_tokens})

    # -------------------------------------------------------------- capture
    def capture(self, prompts: list[str], hooks: str | list[str] | None = "all", *,
                max_tokens: int = 256, batch_prompts: bool = False,
                max_batch_tokens: int = 512,
                store_dtype: str = "float32", topk: int = 10, name: str | None = None,
                wait: bool = True, poll_seconds: float = 0.5) -> dict:
        """Capture activations. With ``wait=True`` (default) blocks until done and
        returns the capture result; otherwise returns the job."""
        body = {"prompts": prompts, "hooks": hooks, "max_tokens": max_tokens,
                "batch_prompts": batch_prompts, "max_batch_tokens": max_batch_tokens,
                "store_dtype": store_dtype,
                "topk": topk, "name": name}
        job = self._json("POST", "/captures", json=body)
        if not wait:
            return job
        return self.wait(job["id"], poll_seconds)["result"]

    def job(self, job_id: str) -> dict:
        return self._json("GET", f"/jobs/{job_id}")

    def wait(self, job_id: str, poll_seconds: float = 0.5) -> dict:
        while True:
            job = self.job(job_id)
            if job["status"] == "complete":
                return job
            if job["status"] == "failed":
                raise EngineError(f"Job {job_id} failed: {job['error']}")
            time.sleep(poll_seconds)

    # ----------------------------------------------------------------- runs
    def runs(self) -> list[dict]:
        return self._json("GET", "/runs")

    def run(self, run_id: str) -> dict:
        return self._json("GET", f"/runs/{run_id}")

    def delete_run(self, run_id: str) -> dict:
        return self._json("DELETE", f"/runs/{run_id}")

    def prompts(self, run_id: str) -> list[dict]:
        return self._json("GET", f"/runs/{run_id}/prompts")

    def prompt(self, run_id: str, idx: int) -> dict:
        return self._json("GET", f"/runs/{run_id}/prompts/{idx}")

    def topk(self, run_id: str, idx: int) -> dict:
        return self._json("GET", f"/runs/{run_id}/prompts/{idx}/topk")

    def activations(self, run_id: str, idx: int, hook: str) -> np.ndarray:
        r = self._req("GET", f"/runs/{run_id}/prompts/{idx}/activations/{hook}",
                      params={"format": "npy"})
        return np.load(io.BytesIO(r.content), allow_pickle=False)
