"""Command line: ``lensdebug serve | capture | runs``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def read_prompts(path: str) -> list[str]:
    """One prompt per line (.txt), or a JSON list / JSONL with a "prompt" or "text" field."""
    text = Path(path).read_text(encoding="utf-8")
    if path.endswith(".json"):
        data = json.loads(text)
        return [d if isinstance(d, str) else d.get("prompt") or d["text"] for d in data]
    if path.endswith(".jsonl"):
        out = []
        for line in text.splitlines():
            if line.strip():
                d = json.loads(line)
                out.append(d if isinstance(d, str) else d.get("prompt") or d["text"])
        return out
    return [line for line in text.splitlines() if line.strip()]


def _add_model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--backend", default="tl_bridge")
    p.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    p.add_argument("--dtype", default=None, help="bf16, fp16 or fp32 (default: model's own)")
    p.add_argument("--revision", default=None)


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .api import create_app
    from .session import Session

    session = Session(args.store)
    if args.model:
        info = session.load(args.model, backend=args.backend, device=args.device,
                            dtype=args.dtype, revision=args.revision).info
        print(f"Loaded {info.name} ({info.n_layers} layers, {info.dtype}, {info.device})")
    uvicorn.run(create_app(session), host=args.host, port=args.port)
    return 0


def cmd_capture(args: argparse.Namespace) -> int:
    from .capture import CaptureConfig
    from .session import Session

    prompts = read_prompts(args.prompts)
    session = Session(args.store)
    session.load(args.model, backend=args.backend, device=args.device, dtype=args.dtype,
                 revision=args.revision)
    hooks = args.hooks.split(",") if args.hooks and args.hooks != "all" else "all"
    cfg = CaptureConfig(hooks=hooks, max_tokens=args.max_tokens, batch_prompts=args.batch,
                        max_batch_tokens=args.max_batch_tokens, store_dtype=args.store_dtype,
                        name=args.name)

    def progress(done: int, total: int) -> None:
        print(f"\r  {done}/{total} prompts", end="", file=sys.stderr, flush=True)

    result = session.capture(prompts, cfg, progress)
    print(file=sys.stderr)
    print(json.dumps(result.to_dict(), indent=2))
    return 0


def cmd_runs(args: argparse.Namespace) -> int:
    from .store import ActivationStore

    store = ActivationStore(args.store)
    for r in store.list_runs():
        print(f"{r.id}  {r.status:9s} {r.model_name:30s} prompts={r.n_prompts:<5d}"
              f" tokens={r.n_tokens:<7d} hooks={len(r.hooks)}  {r.name or ''}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="lensdebug")
    parser.add_argument("--store", default="./lensdebug-store", help="activation store folder")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("serve", help="run the engine API")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--model", default=None, help="model to load at startup")
    _add_model_args(p)
    p.set_defaults(fn=cmd_serve)

    p = sub.add_parser("capture", help="capture activations for a prompt file")
    p.add_argument("model")
    p.add_argument("prompts", help=".txt (one per line), .json or .jsonl")
    p.add_argument("--hooks", default="all",
                   help="'all', kinds (resid_post,attn_pattern) or points (L3.resid_post)")
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--batch", action="store_true",
                   help="batch prompts by length: ~10x faster, but bf16 values then depend "
                        "slightly on which prompts share a batch")
    p.add_argument("--max-batch-tokens", type=int, default=512,
                   help="token budget per batch with --batch")
    p.add_argument("--store-dtype", default="float32", choices=["float32", "float16"])
    p.add_argument("--name", default=None)
    _add_model_args(p)
    p.set_defaults(fn=cmd_capture)

    p = sub.add_parser("runs", help="list capture runs in the store")
    p.set_defaults(fn=cmd_runs)

    args = parser.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
