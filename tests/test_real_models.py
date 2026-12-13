"""Real weights (downloads from the Hugging Face Hub). Run with ``pytest --run-slow``."""

import numpy as np
import pytest

from lensdebug.adapters import load_model
from lensdebug.capture import CaptureConfig, CaptureEngine
from lensdebug.store import ActivationStore


@pytest.mark.slow
@pytest.mark.parametrize("name", ["gpt2", "EleutherAI/pythia-70m"])
def test_real_model_capture(name, tmp_path):
    ad = load_model(name, device="cpu", dtype="float32")
    store = ActivationStore(tmp_path)
    res = CaptureEngine(ad, store).capture(
        ["The Eiffel Tower is in the city of", "1, 2, 3, 4,"], CaptureConfig(topk=5))
    ids, _ = store.topk(res.run_id, 0)
    top5 = [t.strip() for t in ad.decode([int(i) for i in ids[-1]])]
    assert all(top5)
    if name == "gpt2":
        # With the BOS token TransformerLens prepends, GPT-2 small ranks " London" first
        # and " Paris" second (plain HF GPT-2 with a BOS gives the same ranking).
        assert "Paris" in top5
    resid = store.activations(res.run_id, f"L{ad.info.n_layers - 1}.resid_post", 1)
    assert np.isfinite(resid).all()
