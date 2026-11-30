import math

import pytest
from mlx_lm import load

from safetensorstomlx.convert import convert
from safetensorstomlx.errors import EvaluationError
from safetensorstomlx.evaluate import load_eval_text, measure, perplexity
from safetensorstomlx.presets import get_preset


@pytest.fixture(scope="module")
def loaded(tiny_model):
    return load(str(tiny_model))


def test_perplexity_finite_and_above_one(loaded, eval_file):
    model, tok = loaded
    tokens = tok.encode(eval_file.read_text())[:300]
    ppl, stderr, count = perplexity(model, tokens, seq_len=32)
    assert math.isfinite(ppl) and ppl > 1
    assert math.isfinite(stderr) and stderr >= 0
    assert count == ((len(tokens) - 1) // 32) * 32


def test_random_model_perplexity_is_near_vocab_size(loaded, eval_file):
    model, tok = loaded
    ppl, _, _ = perplexity(model, tok.encode(eval_file.read_text())[:300], seq_len=32)
    assert ppl < 3 * len(tok)


@pytest.mark.parametrize("n", [0, 1])
def test_too_few_tokens(loaded, n):
    model, _ = loaded
    with pytest.raises(EvaluationError, match="fewer than 2"):
        perplexity(model, [5] * n, seq_len=8)


def test_two_tokens_is_enough(loaded):
    model, _ = loaded
    ppl, stderr, count = perplexity(model, [5, 6], seq_len=8)
    assert count == 1 and math.isfinite(ppl) and stderr == 0.0


def test_measure_fields(tiny_model, tmp_path, eval_file):
    out = tmp_path / "q4"
    convert(tiny_model, out, get_preset("q4"))
    m = measure(
        out, "q4", eval_file.read_text(), seq_len=32, max_eval_tokens=200,
        prompt_tokens=16, generation_tokens=8,
    )  # fmt: skip
    assert m.preset == "q4"
    assert m.nbytes == (out / "model.safetensors").stat().st_size
    assert 2 < m.bits_per_weight < 8
    assert math.isfinite(m.perplexity) and m.perplexity > 1
    assert m.eval_tokens > 0
    assert m.prompt_tokens == 16
    assert m.generation_tokens == 8
    assert m.prompt_tps > 0 and m.generation_tps > 0
    assert m.peak_memory > 0
    assert m.load_seconds >= 0


def test_measure_short_text(tiny_model, tmp_path):
    with pytest.raises(EvaluationError):
        measure(tiny_model, "none", "", prompt_tokens=4, generation_tokens=2)


def test_load_eval_text_default():
    name, text = load_eval_text()
    assert name == "built-in sample"
    assert len(text) > 1000


def test_load_eval_text_custom(tmp_path):
    f = tmp_path / "mine.txt"
    f.write_text("héllo world", encoding="utf-8")
    assert load_eval_text(f) == ("mine.txt", "héllo world")
    assert load_eval_text(str(f))[0] == "mine.txt"


def test_load_eval_text_missing(tmp_path):
    with pytest.raises(EvaluationError, match="Could not read"):
        load_eval_text(tmp_path / "nope.txt")
