"""Milestone 1 exit check.

Capture every hook point (resid_pre, attn_pattern, attn_out, mlp_out,
resid_post at every layer) for 100 prompts on Gemma 3 1B, reload all of it
from disk in a fresh store, and confirm peak GPU memory stays inside the
budget (4 GB by default, for an RTX 3050 laptop GPU).

    python scripts/exit_check.py                       # google/gemma-3-1b-it, bf16, cuda
    python scripts/exit_check.py --model gpt2 --device cpu --budget-gb 0   # quick smoke run

Gemma 3 is gated on the Hugging Face Hub: accept the licence on the model page
and run ``hf auth login`` once before the first run.
"""

from __future__ import annotations

import argparse
import itertools
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from lensdebug.adapters import load_model
from lensdebug.capture import CaptureConfig, CaptureEngine, pad_batch, plan_batches
from lensdebug.hooks import HookKind, HookPoint, all_hook_points
from lensdebug.store import ActivationStore

TOPICS = [
    "bread", "photosynthesis", "the French Revolution", "black holes", "compound interest",
    "the immune system", "sorting algorithms", "volcanoes", "jazz", "climate change",
    "the stock market", "chess openings", "vaccines", "the Roman Empire", "machine learning",
    "coffee", "earthquakes", "the printing press", "DNA", "electric cars",
]
TEMPLATES = [
    "Explain {t} to a ten-year-old.",
    "Write a short poem about {t}.",
    "What are three surprising facts about {t}?",
    "Give me a one-paragraph summary of {t}, then list two common misconceptions about it.",
    (
        "I'm writing an essay on {t}. Suggest an outline with an introduction, three sections "
        "and a conclusion, and tell me which sources a student could check for each section."
    ),
]


def make_prompts(n: int) -> list[str]:
    combos = itertools.product(TEMPLATES, TOPICS)
    return [tpl.format(t=topic) for tpl, topic in itertools.islice(combos, n)]


def rel_error(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).norm() / (b.norm() + 1e-6))


def gib(n: int | None) -> str:
    return "n/a" if n is None else f"{n / 2**30:.2f} GiB"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", default="google/gemma-3-1b-it")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--n-prompts", type=int, default=100)
    ap.add_argument("--no-chat-template", action="store_true",
                    help="feed raw prompts instead of the model's chat format")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--batch", action="store_true",
                    help="batch prompts by length (faster; bf16 values depend on the batch)")
    ap.add_argument("--max-batch-tokens", type=int, default=512)
    ap.add_argument("--store-dtype", default="float32", choices=["float32", "float16"])
    ap.add_argument("--budget-gb", type=float, default=4.0,
                    help="peak reserved GPU memory must stay under this (0 = don't check)")
    ap.add_argument("--store", default=None, help="store folder (default: a temp folder)")
    ap.add_argument("--keep", action="store_true", help="keep the store afterwards")
    ap.add_argument("--report", default="exit_check_report.json")
    args = ap.parse_args()

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA is not available. Pass --device cpu to run on the CPU.")
        return 2
    store_dir = Path(args.store or tempfile.mkdtemp(prefix="lensdebug-exit-"))
    cuda = args.device.startswith("cuda")
    checks: dict[str, bool] = {}

    print(f"Loading {args.model} ({args.dtype}, {args.device}) ...")
    t0 = time.perf_counter()
    ad = load_model(args.model, device=args.device, dtype=args.dtype)
    load_s = time.perf_counter() - t0
    info = ad.info
    after_load = torch.cuda.memory_allocated() if cuda else None
    print(f"  {info.architecture}: {info.n_layers} layers, d_model {info.d_model}, "
          f"{info.n_heads} heads, vocab {info.d_vocab}, {info.n_params / 1e6:.0f}M params, "
          f"loaded in {load_s:.1f}s, weights on GPU {gib(after_load)}")

    prompts = make_prompts(args.n_prompts)
    tok = ad.bridge.tokenizer
    if not args.no_chat_template and getattr(tok, "chat_template", None):
        prompts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                           add_generation_prompt=True) for p in prompts]
        # the template already includes BOS; the bridge adds another, so strip it here
        if tok.bos_token:
            prompts = [p.removeprefix(tok.bos_token) for p in prompts]

    hooks = all_hook_points(info.n_layers)
    store = ActivationStore(store_dir)
    print(f"Capturing {len(hooks)} hook points for {len(prompts)} prompts into {store_dir} ...")
    res = CaptureEngine(ad, store).capture(
        prompts,
        CaptureConfig(hooks="all", max_tokens=args.max_tokens, batch_prompts=args.batch,
                      max_batch_tokens=args.max_batch_tokens, store_dtype=args.store_dtype,
                      name="exit-check"),
        on_progress=lambda d, t: print(f"\r  {d}/{t} prompts", end="", flush=True),
    )
    print()
    peak_reserved = torch.cuda.max_memory_reserved() if cuda else None
    print(f"  {res.n_tokens} tokens in {res.seconds:.1f}s, peak allocated "
          f"{gib(res.peak_vram_bytes)}, peak reserved {gib(peak_reserved)}, "
          f"on disk {res.disk_bytes / 2**30:.2f} GiB")
    store.close()

    # ---- reload everything from a fresh store object
    print("Reloading every hook point for every prompt from disk ...")
    t0 = time.perf_counter()
    store = ActivationStore(store_dir)
    run = store.get_run(res.run_id)
    checks["run complete"] = run.status == "complete"
    checks["all prompts stored"] = run.n_prompts == len(prompts)
    checks["all hooks stored"] = len(run.hooks) == len(hooks)
    bad: list[str] = []
    n_arrays = 0
    for p in store.prompts(run.id):
        for name in run.hooks:
            hp = HookPoint.parse(name)
            arr = store.activations(run.id, hp, p.idx)
            n_arrays += 1
            want = ((info.n_heads, p.n_tokens, p.n_tokens) if hp.kind is HookKind.ATTN_PATTERN
                    else (p.n_tokens, info.d_model))
            if arr.shape != want or not np.isfinite(arr).all():
                bad.append(f"prompt {p.idx} {name}: shape {arr.shape}, finite "
                           f"{bool(np.isfinite(arr).all())}")
    reload_s = time.perf_counter() - t0
    checks["every array has the right shape and is finite"] = not bad
    print(f"  {n_arrays} arrays reloaded in {reload_s:.1f}s")
    for line in bad[:10]:
        print("   ", line)

    # ---- stored values match the model, recomputed in the batch they were captured in.
    # The same batch gives the same kernels, so this checks the disk round trip exactly.
    # Running a prompt on its own instead is reported separately: in bf16 the result
    # depends a little on batch shape (different matmul kernels round differently).
    records = store.prompts(run.id)
    lengths = [p.n_tokens for p in records]
    batches = plan_batches(lengths, CaptureConfig(batch_prompts=args.batch,
                                                  max_batch_tokens=args.max_batch_tokens))
    same_batch_worst = 0.0
    alone_drift: dict[str, float] = {}
    for idx in sorted({0, len(prompts) // 2, len(prompts) - 1}):
        batch = next(b for b in batches if idx in b)
        row, n = batch.index(idx), lengths[idx]
        in_batch: dict[str, torch.Tensor] = {}
        alone: dict[str, torch.Tensor] = {}
        ad.run_with_capture(
            pad_batch([records[i].token_ids for i in batch], ad.pad_token_id), hooks,
            lambda hp, a, d=in_batch, r=row: d.__setitem__(hp.name, a[r].float().cpu()),
        )
        ad.run_with_capture(
            torch.tensor([records[idx].token_ids]), hooks,
            lambda hp, a, d=alone: d.__setitem__(hp.name, a[0].float().cpu()),
        )
        for name in run.hooks:
            hp = HookPoint.parse(name)
            stored = torch.from_numpy(store.activations(run.id, hp, idx).astype(np.float32))
            fresh = in_batch[name]
            fresh = fresh[:, :n, :n] if hp.kind is HookKind.ATTN_PATTERN else fresh[:n]
            same_batch_worst = max(same_batch_worst, rel_error(stored, fresh))
            kind = hp.kind.value
            alone_drift[kind] = max(alone_drift.get(kind, 0.0), rel_error(stored, alone[name]))
    tol = 1e-3 if info.dtype in ("bfloat16", "float16") else 1e-5
    checks[f"stored == recomputed in the same batch (worst rel. error {same_batch_worst:.1e}"
           f" <= {tol:.0e})"] = same_batch_worst <= tol

    if cuda and args.budget_gb > 0:
        budget = args.budget_gb * 2**30
        checks[f"peak reserved GPU memory {gib(peak_reserved)} <= {args.budget_gb} GB"] = (
            peak_reserved is not None and peak_reserved <= budget)

    report = {
        "model": info.to_dict(), "n_prompts": len(prompts), "n_hooks": len(hooks),
        "n_tokens": res.n_tokens, "capture_seconds": res.seconds, "reload_seconds": reload_s,
        "load_seconds": load_s, "weights_gpu_bytes": after_load,
        "peak_allocated_bytes": res.peak_vram_bytes, "peak_reserved_bytes": peak_reserved,
        "disk_bytes": res.disk_bytes, "checks": checks,
        "same_batch_rel_error": same_batch_worst,
        "batch_of_one_rel_error_by_kind": alone_drift,
        "gpu": torch.cuda.get_device_name() if cuda else None,
        "torch": torch.__version__,
    }
    Path(args.report).write_text(json.dumps(report, indent=2))
    store.close()
    if not args.keep and args.store is None:
        shutil.rmtree(store_dir, ignore_errors=True)

    print("\nFor information: the same prompts run alone instead of in their batch differ from")
    print("the stored values by (worst relative error per kind):")
    for kind, err in alone_drift.items():
        print(f"  {kind:13s} {err:.1e}")
    print("\nChecks:")
    for name, ok in checks.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    ok = all(checks.values())
    print(f"\nExit check {'PASSED' if ok else 'FAILED'}. Report: {args.report}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
