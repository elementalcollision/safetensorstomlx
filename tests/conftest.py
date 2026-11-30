"""Shared fixtures: a tiny Llama checkpoint built locally, without torch or the network."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import mlx.core as mx
import pytest

# Must happen before mlx_lm.generate is imported (it creates a generation stream on the
# default device at import time).
if os.environ.get("ST2MLX_TEST_DEVICE") == "cpu":
    mx.set_default_device(mx.cpu)

HIDDEN = 64
INTERMEDIATE = 128
LAYERS = 8
HEADS = 4
KV_HEADS = 2

TRAIN_TEXT = (
    """
The quick brown fox jumps over the lazy dog while the sun sets behind the quiet hills.
A small model can still learn a few words if the text is simple and the vocabulary is short.
Every morning the baker opens the shop, lights the oven and shapes the dough by hand.
Rivers carry water from the mountains to the sea, passing through villages and fields.
In winter the nights are long and the streets are covered with snow and soft lamplight.
Numbers like one two three four five six seven eight nine ten are easy to count aloud.
Quantisation reduces the number of bits used for each weight, trading accuracy for size.
Perplexity measures how surprised a language model is by the text it is asked to predict.
The library keeps its oldest books on the highest shelf, next to a window facing the garden.
She wrote a letter to her friend about the journey, the weather and the strange old bridge.
Engineers test every change twice, once by hand and once with a script that never gets tired.
A cat sat on the mat and watched the rain fall against the glass for most of the afternoon.
"""
    * 4
)


def _write_tokenizer(directory: Path) -> int:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=400,
        special_tokens=["<unk>", "<s>", "</s>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(TRAIN_TEXT.splitlines(), trainer)
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok, bos_token="<s>", eos_token="</s>", unk_token="<unk>"
    )
    fast.save_pretrained(directory)
    return len(fast)


def _random(key, shape):
    return (mx.random.normal(shape, key=key) * 0.05).astype(mx.bfloat16)


def _build_weights(vocab: int) -> dict[str, mx.array]:
    mx.random.seed(0)
    keys = iter(mx.random.split(mx.random.key(0), 400))
    head_dim = HIDDEN // HEADS
    w: dict[str, mx.array] = {
        "model.embed_tokens.weight": _random(next(keys), (vocab, HIDDEN)),
        "model.norm.weight": mx.ones((HIDDEN,), dtype=mx.bfloat16),
        "lm_head.weight": _random(next(keys), (vocab, HIDDEN)),
    }
    for i in range(LAYERS):
        p = f"model.layers.{i}."
        w[p + "self_attn.q_proj.weight"] = _random(next(keys), (HEADS * head_dim, HIDDEN))
        w[p + "self_attn.k_proj.weight"] = _random(next(keys), (KV_HEADS * head_dim, HIDDEN))
        w[p + "self_attn.v_proj.weight"] = _random(next(keys), (KV_HEADS * head_dim, HIDDEN))
        w[p + "self_attn.o_proj.weight"] = _random(next(keys), (HIDDEN, HEADS * head_dim))
        w[p + "mlp.gate_proj.weight"] = _random(next(keys), (INTERMEDIATE, HIDDEN))
        w[p + "mlp.up_proj.weight"] = _random(next(keys), (INTERMEDIATE, HIDDEN))
        w[p + "mlp.down_proj.weight"] = _random(next(keys), (HIDDEN, INTERMEDIATE))
        w[p + "input_layernorm.weight"] = mx.ones((HIDDEN,), dtype=mx.bfloat16)
        w[p + "post_attention_layernorm.weight"] = mx.ones((HIDDEN,), dtype=mx.bfloat16)
    return w


@pytest.fixture(scope="session")
def tiny_model(tmp_path_factory) -> Path:
    """A tiny Llama checkpoint (bfloat16, single safetensors file) with a local tokenizer."""
    path = tmp_path_factory.mktemp("tiny-llama")
    vocab = _write_tokenizer(path)
    config = {
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "vocab_size": vocab,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000,
        "max_position_embeddings": 512,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
    }
    (path / "config.json").write_text(json.dumps(config, indent=2))
    mx.save_safetensors(
        str(path / "model.safetensors"), _build_weights(vocab), metadata={"format": "pt"}
    )
    return path


@pytest.fixture(scope="session")
def tiny_model_sharded(tiny_model, tmp_path_factory) -> Path:
    """The same model split over two shards with a model.safetensors.index.json."""
    path = tmp_path_factory.mktemp("tiny-llama-sharded")
    for item in tiny_model.iterdir():
        if item.name != "model.safetensors":
            shutil.copy(item, path / item.name)
    weights = mx.load(str(tiny_model / "model.safetensors"))
    names = sorted(weights)
    half = len(names) // 2
    shards = {
        "model-00001-of-00002.safetensors": names[:half],
        "model-00002-of-00002.safetensors": names[half:],
    }
    weight_map = {}
    total = 0
    for file, tensor_names in shards.items():
        mx.save_safetensors(
            str(path / file), {n: weights[n] for n in tensor_names}, metadata={"format": "pt"}
        )
        for n in tensor_names:
            weight_map[n] = file
            total += weights[n].nbytes
    index = {"metadata": {"total_size": total}, "weight_map": weight_map}
    (path / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
    return path


@pytest.fixture
def model_copy(tiny_model, tmp_path) -> Path:
    """A throwaway copy of the tiny model, for tests that edit the checkpoint."""
    dest = tmp_path / "copy"
    shutil.copytree(tiny_model, dest)
    return dest


@pytest.fixture(scope="session")
def eval_file(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("eval") / "sample.txt"
    path.write_text(TRAIN_TEXT)
    return path
