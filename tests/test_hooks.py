import pytest

from lensdebug.capture import CaptureConfig, make_batches, pad_batch, plan_batches
from lensdebug.hooks import HookKind, HookPoint, all_hook_points, resolve_hooks


def test_hook_point_roundtrip():
    hp = HookPoint("resid_post", 3)
    assert hp.name == "L3.resid_post"
    assert HookPoint.parse("L3.resid_post") == hp
    assert hp.kind is HookKind.RESID_POST


def test_parse_rejects_garbage():
    with pytest.raises(ValueError):
        HookPoint.parse("blocks.3.hook_resid_post")
    with pytest.raises(ValueError):
        HookPoint.parse("L3.not_a_kind")


def test_resolve_hooks():
    assert len(resolve_hooks("all", 4)) == 4 * len(HookKind)
    assert resolve_hooks(None, 2) == all_hook_points(2)
    assert [h.name for h in resolve_hooks(["resid_post"], 2)] == ["L0.resid_post", "L1.resid_post"]
    assert resolve_hooks(["L1.mlp_out", "L1.mlp_out"], 2) == [HookPoint("mlp_out", 1)]
    with pytest.raises(ValueError):
        resolve_hooks(["L9.mlp_out"], 2)


def test_make_batches_respects_budget():
    lengths = [5, 1, 9, 3, 3, 20]
    batches = make_batches(lengths, max_batch_tokens=10)
    assert sorted(i for b in batches for i in b) == list(range(len(lengths)))
    for b in batches:
        assert len(b) == 1 or len(b) * max(lengths[i] for i in b) <= 10


def test_plan_batches_defaults_to_one_prompt_each():
    lengths = [5, 1, 9]
    assert plan_batches(lengths, CaptureConfig()) == [[0], [1], [2]]
    cfg = CaptureConfig(batch_prompts=True, max_batch_tokens=10)
    assert plan_batches(lengths, cfg) == make_batches(lengths, 10)


def test_pad_batch():
    t = pad_batch([[1, 2, 3], [4]], pad_id=0)
    assert t.tolist() == [[1, 2, 3], [4, 0, 0]]
