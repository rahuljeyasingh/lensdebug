import numpy as np
import pytest
import torch

from lensdebug.capture import CaptureConfig, CaptureEngine
from lensdebug.hooks import HookPoint, all_hook_points
from lensdebug.store import ActivationStore


def single_prompt_activations(adapter, text):
    tokens = torch.tensor([adapter.tokenize(text).token_ids])
    got = {}
    logits = adapter.run_with_capture(tokens, all_hook_points(adapter.info.n_layers),
                                      lambda hp, a: got.__setitem__(hp.name, a[0].float().numpy()))
    return got, logits[0]


def test_capture_and_reload_all_hooks(adapter, prompts, tmp_path):
    store = ActivationStore(tmp_path / "store")
    # small batch budget forces several padded batches
    result = CaptureEngine(adapter, store).capture(
        prompts, CaptureConfig(batch_prompts=True, max_batch_tokens=16, topk=5, name="t"))
    assert result.n_prompts == len(prompts)
    assert result.n_hooks == 5 * adapter.info.n_layers
    store.close()

    # reopen from disk, as a new process would
    store = ActivationStore(tmp_path / "store")
    run = store.get_run(result.run_id)
    assert run.status == "complete" and run.n_prompts == len(prompts)
    assert run.n_tokens == sum(p.n_tokens for p in store.prompts(run.id))
    for idx, text in enumerate(prompts):
        expected, logits = single_prompt_activations(adapter, text)
        p = store.prompt(run.id, idx)
        assert p.text == text
        for name in run.hooks:
            got = store.activations(run.id, name, idx)
            # batched + padded capture equals running the prompt alone
            np.testing.assert_allclose(got, expected[name], atol=1e-5, rtol=1e-4, err_msg=name)
        ids, _vals = store.topk(run.id, idx)
        assert ids.shape == (p.n_tokens, 5)
        np.testing.assert_array_equal(ids[:, 0], logits.argmax(-1).numpy())
    stack = store.layer_stack(run.id, "resid_post", 0)
    assert stack.shape == (adapter.info.n_layers, store.prompt(run.id, 0).n_tokens,
                           adapter.info.d_model)


def test_capture_subset_and_float16(gpt2_adapter, prompts, tmp_path):
    store = ActivationStore(tmp_path)
    cfg = CaptureConfig(hooks=["resid_post", "L0.attn_pattern"], store_dtype="float16")
    res = CaptureEngine(gpt2_adapter, store).capture(prompts[:3], cfg)
    run = store.get_run(res.run_id)
    assert run.hooks == ["L0.attn_pattern", "L0.resid_post", "L1.resid_post", "L2.resid_post"]
    arr = store.activations(run.id, "L1.resid_post", 2)
    assert arr.dtype == np.float16
    with pytest.raises(KeyError):
        store.activations(run.id, "L1.mlp_out", 0)


def test_failed_capture_is_marked(gpt2_adapter, tmp_path):
    store = ActivationStore(tmp_path)

    class Boom(Exception):
        pass

    def progress(done, total):
        raise Boom

    with pytest.raises(Boom):
        CaptureEngine(gpt2_adapter, store).capture(["the cat", "the dog"],
                                                   CaptureConfig(max_batch_tokens=1),
                                                   on_progress=progress)
    assert store.list_runs()[0].status == "failed"


def test_delete_run(gpt2_adapter, tmp_path):
    store = ActivationStore(tmp_path)
    res = CaptureEngine(gpt2_adapter, store).capture(["the cat"], CaptureConfig(hooks="mlp_out"))
    store.delete_run(res.run_id)
    assert store.list_runs() == []
    with pytest.raises(KeyError):
        store.activations(res.run_id, HookPoint("mlp_out", 0), 0)


def test_default_capture_matches_single_runs_exactly(gpt2_adapter, prompts, tmp_path):
    """By default each prompt runs alone, so stored values equal a live run bit for bit."""
    store = ActivationStore(tmp_path)
    res = CaptureEngine(gpt2_adapter, store).capture(prompts[:4])
    run = store.get_run(res.run_id)
    assert run.meta["batch_prompts"] is False
    for idx, text in enumerate(prompts[:4]):
        expected, _ = single_prompt_activations(gpt2_adapter, text)
        for name in run.hooks:
            np.testing.assert_array_equal(store.activations(run.id, name, idx), expected[name])
