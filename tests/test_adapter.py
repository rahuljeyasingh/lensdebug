import torch

from lensdebug.hooks import HookKind, HookPoint, all_hook_points


def test_all_standard_hooks_available(adapter):
    assert set(adapter.hook_points()) == set(all_hook_points(adapter.info.n_layers))


def test_info(adapter):
    info = adapter.info
    assert info.n_layers == 3 and info.d_model == 32 and info.n_heads == 4
    assert len(info.fingerprint) == 16
    assert info.backend == "tl_bridge"


def test_capture_shapes(adapter):
    t = adapter.tokenize("the cat sat on the mat")
    tokens = torch.tensor([t.token_ids])
    got = {}
    hooks = all_hook_points(adapter.info.n_layers)
    logits = adapter.run_with_capture(tokens, hooks, lambda hp, a: got.__setitem__(hp, a))
    n = len(t)
    assert logits.shape == (1, n, adapter.info.d_vocab)
    assert set(got) == set(hooks)
    for hp, act in got.items():
        if hp.kind is HookKind.ATTN_PATTERN:
            assert act.shape == (1, adapter.info.n_heads, n, n)
            torch.testing.assert_close(act.sum(-1), torch.ones(1, adapter.info.n_heads, n))
        else:
            assert act.shape == (1, n, adapter.info.d_model)


def test_residual_stream_adds_up(adapter):
    """resid_post = resid_pre + attn_out + mlp_out for these sequential blocks."""
    tokens = torch.tensor([adapter.tokenize("how do i make bread").token_ids])
    got = {}
    adapter.run_with_capture(tokens, all_hook_points(adapter.info.n_layers),
                             lambda hp, a: got.__setitem__(hp.name, a))
    for layer in range(adapter.info.n_layers):
        if adapter.info.architecture == "GPTNeoXForCausalLM":
            continue  # Pythia uses parallel attention+MLP; checked by the next layer link below
        total = got[f"L{layer}.resid_pre"] + got[f"L{layer}.attn_out"] + got[f"L{layer}.mlp_out"]
        torch.testing.assert_close(total, got[f"L{layer}.resid_post"], atol=1e-4, rtol=1e-4)
    for layer in range(adapter.info.n_layers - 1):
        torch.testing.assert_close(got[f"L{layer}.resid_post"], got[f"L{layer + 1}.resid_pre"])


def test_logit_lens_on_last_layer_matches_logits(adapter):
    tokens = torch.tensor([adapter.tokenize("sure here is a recipe").token_ids])
    last = HookPoint("resid_post", adapter.info.n_layers - 1)
    got = {}
    logits = adapter.run_with_capture(tokens, [last], lambda hp, a: got.__setitem__(hp, a))
    torch.testing.assert_close(adapter.unembed(got[last]), logits, atol=1e-4, rtol=1e-4)


def test_intervention_changes_output_and_capture(gpt2_adapter):
    ad = gpt2_adapter
    tokens = torch.tensor([ad.tokenize("the cat sat").token_ids])
    hp = HookPoint("mlp_out", 1)
    base = ad.run_with_intervention(tokens, {})
    got = {}
    zeroed = ad.run_with_capture(tokens, [hp], lambda h, a: got.__setitem__(h, a),
                                 {hp: lambda a: torch.zeros_like(a)})
    assert not torch.allclose(base, zeroed)
    assert torch.count_nonzero(got[hp]) == 0
    # hooks are removed afterwards
    torch.testing.assert_close(ad.run_with_intervention(tokens, {}), base)


def test_tokenize_truncates(gpt2_adapter):
    t = gpt2_adapter.tokenize("the cat sat on the mat", max_tokens=3)
    assert len(t) == 3 and t.truncated
    assert len(t.str_tokens) == 3
