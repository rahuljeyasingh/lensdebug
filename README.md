# lensdebug

A debugger for open-weight LLMs. Pin a prompt where a model misbehaves, step
through its layers, find the components and features responsible, and test a
fix by patching or steering, all in one local workspace.

The goal is intuition: anyone who uses it should leave with a better sense of
*why* the model behaves as it does, not just a chart of its internals.

> **Status:** milestone 1 of 5 (engine core). There is no UI yet. What exists:
> the model adapter, the TransformerLens TransformerBridge backend, the capture
> engine, the on-disk activation store, the HTTP API and the Python SDK.
> See the [design doc](https://claude.ai/artifact/7fhBSRLw8FYHuwPwhpgSBW) for the plan.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Gemma 3 is gated on the Hugging Face Hub: accept the licence on the
[model page](https://huggingface.co/google/gemma-3-1b-it) and run
`hf auth login` once.

## Quick start

Capture every hook point for a file of prompts (one per line):

```bash
lensdebug capture google/gemma-3-1b-it prompts.txt --dtype bf16
lensdebug runs
```

Or run the engine and drive it from Python:

```bash
lensdebug serve --model google/gemma-3-1b-it --dtype bf16
```

```python
from lensdebug import Client

c = Client()                                    # http://127.0.0.1:8765
c.forward("The capital of France is", topk=5)   # next-token predictions per position
run = c.capture(["How do I bake bread?", "Tell me a joke."], hooks="all")
resid = c.activations(run["run_id"], 0, "L12.resid_post")    # numpy [tokens, 1152]
pattern = c.activations(run["run_id"], 0, "L3.attn_pattern")  # numpy [heads, tokens, tokens]
```

Interactive API docs are at `http://127.0.0.1:8765/docs` while the server runs.

## Hook points

Every backend exposes the same five kinds at every layer, named
`L<layer>.<kind>`:

| Kind | Shape per prompt | What it is |
|---|---|---|
| `resid_pre` | `[tokens, d_model]` | residual stream entering the block |
| `attn_pattern` | `[heads, tokens, tokens]` | attention weights (query × key) |
| `attn_out` | `[tokens, d_model]` | what attention adds to the stream |
| `mlp_out` | `[tokens, d_model]` | what the MLP adds to the stream |
| `resid_post` | `[tokens, d_model]` | residual stream leaving the block |

A hook spec can be `"all"`, a list of kinds (`["resid_post"]`, meaning every
layer) or a list of points (`["L3.resid_post", "L5.attn_pattern"]`).

## How it fits together

```
 notebooks / web UI ──► Python SDK ──► FastAPI ──► Session (one model on the GPU)
                                                     │
                                       CaptureEngine ┼──► ModelAdapter ──► TransformerBridge
                                                     │                    (nnsight: planned)
                                                     ▼
                                    ActivationStore: Zarr arrays + SQLite index
```

- **Adapter** (`lensdebug/adapters`): the only seam between analysis code and
  a backend. It lists hook points, runs a forward pass that streams each
  activation to a callback, applies interventions, and unembeds residual
  vectors (the logit lens).
- **Capture engine** (`capture.py`): batches prompts by length under a token
  budget, right-pads (exact for causal models), copies each activation to the
  CPU as soon as the forward pass produces it, and writes batch by batch, so
  VRAM use does not grow with the prompt set. It also keeps the top-k final
  predictions per token, never the full logits.
- **Store** (`store.py`): one Zarr group per capture run, token-major and
  chunked along tokens, so one prompt or one layer can be read without the
  rest. SQLite holds models, runs and prompts (text, token ids, token strings).
- **Session** (`session.py`): loads one model at a time, unloading the
  previous one, and serialises GPU work.
- **API / SDK** (`api.py`, `sdk.py`): long captures run as background jobs;
  activations come back as `.npy` bytes.

## Development

```bash
pytest                 # tiny random GPT-2, Pythia and Gemma 3 models, no downloads
pytest --run-slow      # also real GPT-2 small and Pythia-70M from the Hub
python scripts/exit_check.py   # milestone 1 exit check on Gemma 3 1B (needs a GPU)
```

The tests check that batched, padded capture gives the same values as running
each prompt alone, that `resid_post = resid_pre + attn_out + mlp_out`, that the
logit lens on the last layer reproduces the model's logits, and that everything
round-trips through the store and the API.

### Milestone 1 exit check

`scripts/exit_check.py` captures all 130 hook points (26 layers × 5 kinds) for
100 chat-formatted prompts on Gemma 3 1B instruct in bf16, reloads every array
from a fresh store, recomputes three prompts to compare, and checks that peak
reserved GPU memory stays under 4 GB. It writes `exit_check_report.json`.

## Licence

Apache 2.0.
