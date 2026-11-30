import json

import mlx.core as mx
import pytest

import safetensorstomlx.estimate as estimate_mod
from safetensorstomlx.checkpoint import read_checkpoint
from safetensorstomlx.convert import convert
from safetensorstomlx.estimate import (
    FIT_HEADROOM,
    check_fit,
    estimate_exact,
    estimate_from_headers,
    free_disk_bytes,
    resolve_dtype,
)
from safetensorstomlx.presets import get_preset

EXACT_PRESETS = ["none", "q8", "q4", "mxfp4", "nvfp4", "mixed_3_6"]


@pytest.fixture(scope="module")
def converted_total_size(tiny_model, tmp_path_factory):
    """index.json total_size of a real conversion, per preset (converted once each)."""
    root = tmp_path_factory.mktemp("estimate-conv")
    sizes = {}

    def get(name: str) -> int:
        if name not in sizes:
            out = root / name
            convert(tiny_model, out, get_preset(name), backend="lm")
            index = json.loads((out / "model.safetensors.index.json").read_text())
            sizes[name] = index["metadata"]["total_size"]
        return sizes[name]

    return get


@pytest.mark.parametrize("name", EXACT_PRESETS)
def test_exact_estimate_equals_converted_total_size(tiny_model, converted_total_size, name):
    dtype = resolve_dtype(None, read_checkpoint(tiny_model))
    est = estimate_exact(tiny_model, get_preset(name), dtype)
    assert est.exact
    assert est.nbytes == converted_total_size(name)


def test_exact_estimate_with_dtype_cast(tiny_model, tmp_path):
    out = tmp_path / "f32"
    convert(tiny_model, out, get_preset("q4"), dtype="float32", backend="lm")
    total = json.loads((out / "model.safetensors.index.json").read_text())["metadata"]["total_size"]
    assert estimate_exact(tiny_model, get_preset("q4"), "float32").nbytes == total


def test_exact_estimate_sharded(tiny_model, tiny_model_sharded):
    a = estimate_exact(tiny_model, get_preset("q4"), "bfloat16")
    b = estimate_exact(tiny_model_sharded, get_preset("q4"), "bfloat16")
    assert a.nbytes == b.nbytes
    assert a.parameters == b.parameters


@pytest.mark.parametrize("name", ["none", "q8", "q4", "mxfp4", "nvfp4"])
def test_header_estimate_within_two_percent(tiny_model, name):
    ckpt = read_checkpoint(tiny_model)
    dtype = resolve_dtype(None, ckpt)
    preset = get_preset(name)
    approx = estimate_from_headers(ckpt, preset, dtype)
    exact = estimate_exact(tiny_model, preset, dtype)
    assert not approx.exact
    assert abs(approx.nbytes - exact.nbytes) / exact.nbytes < 0.02


def test_header_estimate_mixed_is_close(tiny_model):
    ckpt = read_checkpoint(tiny_model)
    preset = get_preset("mixed_3_6")
    approx = estimate_from_headers(ckpt, preset, "bfloat16")
    exact = estimate_exact(tiny_model, preset, "bfloat16")
    assert abs(approx.nbytes - exact.nbytes) / exact.nbytes < 0.05


def test_header_estimate_text_only_drops_vision_tensors(tmp_path):
    from safetensorstomlx.checkpoint import Checkpoint, TensorInfo

    tensors = (
        TensorInfo("model.layers.0.mlp.up_proj.weight", "BF16", (64, 64), 64 * 64 * 2),
        TensorInfo("vision_tower.blocks.0.proj.weight", "BF16", (64, 64), 64 * 64 * 2),
    )
    ckpt = Checkpoint("x", {}, tensors)
    full = estimate_from_headers(ckpt, get_preset("none"), None)
    text = estimate_from_headers(ckpt, get_preset("none"), None, text_only=True)
    assert text.nbytes == full.nbytes // 2
    assert text.parameters == 64 * 64


def test_estimate_exact_does_not_load_weights(tiny_model):
    mx.clear_cache()
    before = mx.get_active_memory()
    est = estimate_exact(tiny_model, get_preset("q4"), "bfloat16")
    after = mx.get_active_memory()
    assert est.nbytes > 100_000  # there was something to load
    assert after - before < est.nbytes * 0.1


def test_bits_per_weight():
    from safetensorstomlx.estimate import SizeEstimate

    assert SizeEstimate("x", 100, 200, True).bits_per_weight == 4.0
    assert SizeEstimate("x", 100, 0, True).bits_per_weight == 0.0


def test_check_fit_thresholds():
    budget = 1000
    assert check_fit(int(budget * FIT_HEADROOM), budget).verdict == "fits"
    assert check_fit(int(budget * FIT_HEADROOM) + 1, budget).verdict == "tight"
    assert check_fit(budget, budget).verdict == "tight"
    assert check_fit(budget + 1, budget).verdict == "too big"
    assert check_fit(500, budget).ratio == 0.5
    assert check_fit(1, 0).ratio == float("inf")


def test_check_fit_uses_machine_budget_by_default():
    budget, total = estimate_mod.memory_budget()
    assert 0 < budget <= total
    assert check_fit(1).budget == budget


def test_resolve_dtype(tiny_model):
    ckpt = read_checkpoint(tiny_model)
    assert resolve_dtype(None, ckpt) == "bfloat16"
    assert resolve_dtype("float16", ckpt) == "float16"
    with pytest.raises(ValueError, match="dtype must be one of"):
        resolve_dtype("int8", ckpt)


def test_resolve_dtype_float64_source_is_unset(tmp_path):
    from safetensorstomlx.checkpoint import Checkpoint, TensorInfo

    ckpt = Checkpoint("x", {}, (TensorInfo("w", "F64", (2,), 16),))
    assert ckpt.source_dtype == "float64"
    assert resolve_dtype(None, ckpt) is None


def test_free_disk_bytes_on_missing_path(tmp_path):
    free = free_disk_bytes(tmp_path / "a" / "b" / "c")
    assert free > 0
    assert free_disk_bytes(tmp_path) > 0


def test_memory_budget_uses_gpu_figures_when_cpu_is_default():
    import mlx.core as mx

    from safetensorstomlx.estimate import memory_budget

    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        budget, total = memory_budget()
    finally:
        mx.set_default_device(previous)
    assert total > 0
    assert 0 < budget <= total


def test_mixed_rule_value_projection_names_and_vlm_embeddings():
    from safetensorstomlx.estimate import _bits_for
    from safetensorstomlx.presets import get_preset

    p = get_preset("mixed_3_6")
    # Layer 0 of 8 is one of the layers that get more bits.
    assert _bits_for("model.layers.0.self_attn.v_a_proj.weight", p, 8) == 6
    assert _bits_for("model.layers.0.self_attn.v_b_proj.weight", p, 8) == 6
    assert _bits_for("model.layers.0.self_attn.q_proj.weight", p, 8) == 3
    # mlx-lm gives embeddings the low width; mlx-vlm gives them the high one.
    assert _bits_for("model.embed_tokens.weight", p, 8) == 3
    assert _bits_for("model.embed_tokens.weight", p, 8, high_bit_embeddings=True) == 6
