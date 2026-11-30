"""The synthetic checkpoint is itself a claim worth checking."""

import mlx.core as mx
from mlx_lm import load


def test_tiny_model_loads_with_finite_logits(tiny_model):
    model, tokenizer = load(str(tiny_model))
    tokens = mx.array([tokenizer.encode("The quick brown fox")])
    logits = model(tokens)
    mx.eval(logits)
    assert logits.shape[-1] == len(tokenizer)
    assert bool(mx.all(mx.isfinite(logits)).item())


def test_sharded_model_loads_and_matches(tiny_model, tiny_model_sharded):
    a, tok = load(str(tiny_model))
    b, _ = load(str(tiny_model_sharded))
    x = mx.array([tok.encode("The quick brown fox")])
    assert mx.allclose(a(x), b(x)).item()
