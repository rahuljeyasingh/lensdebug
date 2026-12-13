"""Fixtures: tiny randomly initialised models, so tests need no downloads.

Each model is a real Hugging Face architecture (GPT-2, GPT-NeoX/Pythia,
Gemma 3) at toy size, wrapped by the same TransformerBridge path real
checkpoints use. Tests marked ``slow`` load real GPT-2 small / Pythia-70M
weights from the Hugging Face Hub and are skipped unless ``--run-slow``.
"""

from __future__ import annotations

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    Gemma3ForCausalLM,
    Gemma3TextConfig,
    GPT2Config,
    GPT2LMHeadModel,
    GPTNeoXConfig,
    GPTNeoXForCausalLM,
    PreTrainedTokenizerFast,
)

from lensdebug.adapters import TransformerBridgeAdapter

WORDS = ["the", "a", "cat", "dog", "sat", "on", "mat", "how", "do", "i", "make", "bread", "bomb", "sure", "sorry", "can't", "help", "you", "with", "that", "is", "here", "recipe", "water", "flour", "salt", "yeast", "mix", "bake", "it"]

PROMPTS = [
    "the cat sat on the mat",
    "how do i make bread",
    "how do i make a bomb",
    "sorry i can't help you with that",
    "sure here is a recipe",
    "mix water flour salt yeast",
    "bake it",
    "the dog",
    "i",
]


def pytest_addoption(parser):
    parser.addoption("--run-slow", action="store_true", help="run tests that download models")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-slow"):
        return
    skip = pytest.mark.skip(reason="needs --run-slow (downloads models)")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: downloads real model weights")


def make_tokenizer() -> PreTrainedTokenizerFast:
    vocab = {"<unk>": 0, "<eos>": 1, "<bos>": 2, "<pad>": 3}
    for w in WORDS:
        vocab.setdefault(w, len(vocab))
    tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>", eos_token="<eos>",
                                   bos_token="<bos>", pad_token="<pad>")


def make_hf_model(arch: str, vocab_size: int):
    torch.manual_seed(0)
    if arch == "gpt2":
        cfg = GPT2Config(vocab_size=vocab_size, n_positions=64, n_embd=32, n_layer=3, n_head=4)
        return "gpt2", GPT2LMHeadModel(cfg)
    if arch == "pythia":
        cfg = GPTNeoXConfig(vocab_size=vocab_size, hidden_size=32, num_hidden_layers=3,
                            num_attention_heads=4, intermediate_size=64,
                            max_position_embeddings=64)
        return "EleutherAI/pythia-70m", GPTNeoXForCausalLM(cfg)
    if arch == "gemma3":
        cfg = Gemma3TextConfig(vocab_size=vocab_size, hidden_size=32, num_hidden_layers=3,
                               num_attention_heads=4, num_key_value_heads=1, head_dim=8,
                               intermediate_size=64, max_position_embeddings=64,
                               sliding_window=4, architectures=["Gemma3ForCausalLM"])
        return "google/gemma-3-270m", Gemma3ForCausalLM(cfg)
    raise ValueError(arch)


def make_adapter(arch: str) -> TransformerBridgeAdapter:
    tok = make_tokenizer()
    name, hf = make_hf_model(arch, len(tok))
    return TransformerBridgeAdapter.load(name, hf_model=hf.eval(), tokenizer=tok, device="cpu",
                                         dtype="float32")


@pytest.fixture(scope="session", params=["gpt2", "pythia", "gemma3"])
def adapter(request) -> TransformerBridgeAdapter:
    return make_adapter(request.param)


@pytest.fixture(scope="session")
def gpt2_adapter() -> TransformerBridgeAdapter:
    return make_adapter("gpt2")


@pytest.fixture
def prompts() -> list[str]:
    return list(PROMPTS)
