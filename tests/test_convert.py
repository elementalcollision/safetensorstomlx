import json

import mlx.core as mx
import pytest
from mlx_lm import load

import safetensorstomlx.convert as convert_mod
from safetensorstomlx.checkpoint import read_header
from safetensorstomlx.convert import PROVENANCE_FILE, convert
from safetensorstomlx.errors import (
    ConversionError,
    InsufficientDiskError,
    OutputExistsError,
    St2MlxError,
)
from safetensorstomlx.presets import get_preset

PROMPT = "The quick brown fox"


def _logits(path):
    model, tok = load(str(path))
    out = model(mx.array([tok.encode(PROMPT)]))
    mx.eval(out)
    return out


def _weight_dtypes(path):
    return {e["dtype"] for e in read_header(next(path.glob("model*.safetensors"))).values()}


def test_output_layout_and_provenance(tiny_model, tmp_path):
    out = tmp_path / "out"
    result = convert(tiny_model, out, get_preset("none"))
    assert result.output == out.resolve()
    assert result.backend == "mlx-lm"
    assert result.dtype == "bfloat16"
    assert result.nbytes > 0
    names = {p.name for p in out.iterdir()}
    assert {"config.json", "model.safetensors", "tokenizer.json", PROVENANCE_FILE} <= names
    assert "tokenizer_config.json" in names
    assert not (tmp_path / ".out.partial").exists()
    record = json.loads((out / PROVENANCE_FILE).read_text())
    assert record["preset"]["name"] == "none"
    assert record["dtype"] == "bfloat16"
    assert record["backend"] == "mlx-lm"
    assert record["model_type"] == "llama"
    assert record["text_only"] is False
    assert record["versions"]["mlx"]


def test_bf16_source_stays_bf16(tiny_model, tmp_path):
    convert(tiny_model, tmp_path / "out", get_preset("none"))
    assert _weight_dtypes(tmp_path / "out") == {"BF16"}


def test_dtype_float16_casts(tiny_model, tmp_path):
    result = convert(tiny_model, tmp_path / "out", get_preset("none"), dtype="float16")
    assert result.dtype == "float16"
    assert _weight_dtypes(tmp_path / "out") == {"F16"}
    assert json.loads((tmp_path / "out" / PROVENANCE_FILE).read_text())["dtype"] == "float16"


def test_none_preset_matches_source_logits(tiny_model, tmp_path):
    convert(tiny_model, tmp_path / "out", get_preset("none"))
    assert mx.allclose(_logits(tiny_model), _logits(tmp_path / "out"), atol=1e-4).item()


@pytest.mark.parametrize("name", ["q4", "mxfp4", "mixed_3_6"])
def test_quantised_output_loads_with_finite_logits(tiny_model, tmp_path, name):
    out = tmp_path / name
    convert(tiny_model, out, get_preset(name))
    config = json.loads((out / "config.json").read_text())
    assert "quantization" in config
    assert bool(mx.all(mx.isfinite(_logits(out))).item())
    record = json.loads((out / PROVENANCE_FILE).read_text())
    assert record["preset"]["name"] == name
    assert record["preset"]["quantize"] is True


def test_quantised_output_is_smaller(tiny_model, tmp_path):
    full = convert(tiny_model, tmp_path / "a", get_preset("none"))
    small = convert(tiny_model, tmp_path / "b", get_preset("q4"))
    assert small.nbytes < full.nbytes


def test_existing_output_without_force(tiny_model, tmp_path):
    out = tmp_path / "out"
    convert(tiny_model, out, get_preset("none"))
    marker = out / "marker"
    marker.write_text("x")
    with pytest.raises(OutputExistsError, match="--force"):
        convert(tiny_model, out, get_preset("none"))
    assert marker.exists()


def test_force_replaces(tiny_model, tmp_path):
    out = tmp_path / "out"
    convert(tiny_model, out, get_preset("none"))
    (out / "marker").write_text("x")
    convert(tiny_model, out, get_preset("q4"), force=True)
    assert not (out / "marker").exists()
    assert json.loads((out / PROVENANCE_FILE).read_text())["preset"]["name"] == "q4"


def test_output_equal_to_source_refused(model_copy):
    with pytest.raises(OutputExistsError, match="replace the source"):
        convert(model_copy, model_copy, get_preset("none"), force=True)
    assert (model_copy / "model.safetensors").exists()


def test_output_parent_of_source_refused(tmp_path, model_copy):
    with pytest.raises(OutputExistsError, match="replace the source"):
        convert(model_copy, tmp_path, get_preset("none"), force=True)
    assert model_copy.exists()


def test_non_model_directory_refused_even_with_force(tiny_model, tmp_path):
    out = tmp_path / "precious"
    out.mkdir()
    (out / "notes.txt").write_text("keep me")
    with pytest.raises(OutputExistsError, match="does not look like a model"):
        convert(tiny_model, out, get_preset("none"), force=True)
    assert (out / "notes.txt").read_text() == "keep me"


def test_output_is_a_file_refused(tiny_model, tmp_path):
    out = tmp_path / "file"
    out.write_text("x")
    with pytest.raises(OutputExistsError, match="not a directory"):
        convert(tiny_model, out, get_preset("none"), force=True)


def test_empty_existing_directory_is_replaced(tiny_model, tmp_path):
    out = tmp_path / "empty"
    out.mkdir()
    with pytest.raises(OutputExistsError):
        convert(tiny_model, out, get_preset("none"))
    convert(tiny_model, out, get_preset("none"), force=True)
    assert (out / "model.safetensors").exists()


def test_backend_failure_leaves_no_partial_and_no_output(tiny_model, tmp_path, monkeypatch):
    def boom(route, hf_path, destination, *args):
        destination.mkdir()
        (destination / "half.bin").write_text("x")
        raise RuntimeError("backend exploded")

    monkeypatch.setattr(convert_mod, "_run_backend", boom)
    out = tmp_path / "out"
    with pytest.raises(RuntimeError, match="exploded"):
        convert(tiny_model, out, get_preset("none"))
    assert not out.exists()
    assert not (tmp_path / ".out.partial").exists()


def test_backend_failure_keeps_existing_output(tiny_model, tmp_path, monkeypatch):
    out = tmp_path / "out"
    convert(tiny_model, out, get_preset("none"))
    before = (out / "model.safetensors").read_bytes()

    def boom(route, hf_path, destination, *args):
        destination.mkdir()
        raise RuntimeError("backend exploded")

    monkeypatch.setattr(convert_mod, "_run_backend", boom)
    with pytest.raises(RuntimeError):
        convert(tiny_model, out, get_preset("q4"), force=True)
    assert (out / "model.safetensors").read_bytes() == before
    assert not (tmp_path / ".out.partial").exists()


def test_unrelated_partial_name_is_left_alone(tiny_model, tmp_path):
    # Staging directories get unique names, so a file or directory that merely looks
    # like an old staging directory is never deleted.
    lookalike = tmp_path / ".out.partial"
    lookalike.mkdir()
    (lookalike / "keep").write_text("x")
    convert(tiny_model, tmp_path / "out", get_preset("none"))
    assert (lookalike / "keep").read_text() == "x"
    assert (tmp_path / "out" / "model.safetensors").exists()


def test_no_staging_left_after_success_or_failure(tiny_model, tmp_path, monkeypatch):
    convert(tiny_model, tmp_path / "ok", get_preset("none"))

    def boom(*args, **kwargs):
        raise RuntimeError("backend exploded")

    monkeypatch.setattr(convert_mod, "_call_backend", boom)
    with pytest.raises(RuntimeError):
        convert(tiny_model, tmp_path / "bad", get_preset("none"))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["ok"]


def test_failed_swap_restores_previous_output(tiny_model, tmp_path, monkeypatch):
    out = tmp_path / "out"
    convert(tiny_model, out, get_preset("none"))
    before = (out / "model.safetensors").read_bytes()

    real_rename = convert_mod.Path.rename

    def rename(self, target):
        # Let the old output move aside, then fail to move the new one into place.
        if self.name == "model" and self.parent.name.endswith(".partial"):
            raise OSError("simulated rename failure")
        return real_rename(self, target)

    monkeypatch.setattr(convert_mod.Path, "rename", rename)
    with pytest.raises(OSError, match="simulated"):
        convert(tiny_model, out, get_preset("q4"), force=True)
    assert (out / "model.safetensors").read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out"]


def test_backend_value_error_becomes_conversion_error(tiny_model, tmp_path, monkeypatch):
    def reject(*args, **kwargs):
        raise ValueError("Model does not have expected keys for mixed quant.")

    monkeypatch.setattr(convert_mod, "_call_backend", reject)
    with pytest.raises(ConversionError, match="expected keys"):
        convert(tiny_model, tmp_path / "out", get_preset("mixed_3_6"))


def test_vlm_recipe_group_size_is_refused(tiny_model, tmp_path, monkeypatch):
    from safetensorstomlx.routing import Backend, Route

    monkeypatch.setattr(
        convert_mod,
        "choose_route",
        lambda *a, **k: Route(Backend.VLM, "llama", multimodal=True, text_only=False),
    )
    with pytest.raises(St2MlxError, match="group size 64"):
        convert(tiny_model, tmp_path / "out", get_preset("mixed_3_6", group_size=32))


def test_insufficient_disk(tiny_model, tmp_path, monkeypatch):
    monkeypatch.setattr(convert_mod, "free_disk_bytes", lambda path: 0)
    with pytest.raises(InsufficientDiskError, match="free"):
        convert(tiny_model, tmp_path / "out", get_preset("none"))
    assert not (tmp_path / "out").exists()
    assert not (tmp_path / ".out.partial").exists()


def test_upload_repo_requires_mlx_lm_backend(tmp_path):
    pytest.importorskip("mlx_vlm")
    import shutil

    from safetensorstomlx.checkpoint import Checkpoint

    ckpt = Checkpoint("x", {"model_type": "qwen2_5_vl", "vision_config": {}}, (), None)
    with pytest.raises(St2MlxError, match="upload-repo"):
        convert("x", tmp_path / "o", get_preset("none"), checkpoint=ckpt, upload_repo="a/b")
    shutil.rmtree(tmp_path, ignore_errors=True)


def test_remote_code_refused(model_copy, tmp_path):
    config = json.loads((model_copy / "config.json").read_text())
    config["model_file"] = "evil.py"
    (model_copy / "config.json").write_text(json.dumps(config))
    from safetensorstomlx.errors import RemoteCodeError

    with pytest.raises(RemoteCodeError):
        convert(model_copy, tmp_path / "out", get_preset("none"))


def test_sharded_source(tiny_model_sharded, tmp_path):
    convert(tiny_model_sharded, tmp_path / "out", get_preset("q4"))
    assert bool(mx.all(mx.isfinite(_logits(tmp_path / "out"))).item())
