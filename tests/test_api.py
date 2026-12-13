import numpy as np
import pytest
from fastapi.testclient import TestClient

from lensdebug.api import create_app
from lensdebug.sdk import Client, EngineError
from lensdebug.session import Session


@pytest.fixture
def client(gpt2_adapter, tmp_path):
    session = Session(tmp_path / "store")
    app = create_app(session)
    with TestClient(app) as http:
        c = Client(http=http)
        yield c, session
    session.store.close()


def test_no_model_loaded(client):
    c, _ = client
    assert c.health()["model_loaded"] is False
    with pytest.raises(EngineError, match="409"):
        c.model()


def test_capture_roundtrip_via_sdk(client, gpt2_adapter, prompts):
    c, session = client
    session.attach(gpt2_adapter)
    assert c.model()["n_layers"] == 3
    assert "L2.attn_pattern" in c.hooks()

    result = c.capture(prompts[:4], hooks="all", poll_seconds=0.01)
    run_id = result["run_id"]
    assert c.run(run_id)["status"] == "complete"
    assert [p["text"] for p in c.prompts(run_id)] == prompts[:4]

    arr = c.activations(run_id, 1, "L2.resid_post")
    np.testing.assert_array_equal(arr, session.store.activations(run_id, "L2.resid_post", 1))
    pat = c.activations(run_id, 1, "L0.attn_pattern")
    n = c.prompt(run_id, 1)["n_tokens"]
    assert pat.shape == (4, n, n)
    assert len(c.topk(run_id, 1)["ids"]) == n

    with pytest.raises(EngineError, match="404"):
        c.activations(run_id, 1, "L7.resid_post")
    with pytest.raises(EngineError, match="400"):
        c.activations(run_id, 1, "nonsense")

    c.delete_run(run_id)
    assert c.runs() == []


def test_forward_and_tokenize(client, gpt2_adapter):
    c, session = client
    session.attach(gpt2_adapter)
    tok = c.tokenize("the cat sat")
    out = c.forward("the cat sat", topk=3)
    assert out["token_ids"] == tok["token_ids"]
    assert len(out["predictions"]) == len(tok["token_ids"])
    assert len(out["predictions"][0]) == 3
    probs = [p["prob"] for p in out["predictions"][0]]
    assert probs == sorted(probs, reverse=True)


def test_sync_capture_and_bad_request(client, gpt2_adapter):
    c, session = client
    session.attach(gpt2_adapter)
    r = c._json("POST", "/captures", params={"wait": True},
                json={"prompts": ["the cat"], "hooks": ["L0.resid_post"]})
    assert r["n_hooks"] == 1
    with pytest.raises(EngineError, match="400"):
        c._json("POST", "/captures", params={"wait": True},
                json={"prompts": ["the cat"], "hooks": ["L99.resid_post"]})
