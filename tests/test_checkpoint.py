import json
import struct

import pytest

from safetensorstomlx.checkpoint import read_checkpoint, read_header
from safetensorstomlx.errors import CheckpointError


def _write_st(path, header: dict, payload: bytes = b""):
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + payload)


def test_reads_counts_and_dtype_from_headers(tiny_model):
    ckpt = read_checkpoint(tiny_model)
    assert ckpt.model_type == "llama"
    assert ckpt.source_dtype == "bfloat16"
    assert ckpt.num_layers == 8
    assert not ckpt.is_quantized
    v, h, i, layers = ckpt.config["vocab_size"], 64, 128, 8
    attn = h * h + 2 * (h // 2 * h) + h * h  # q, k, v (kv dim 32), o
    mlp = 3 * h * i
    per_layer = attn + mlp + 2 * h
    expected = 2 * v * h + h + layers * per_layer
    assert ckpt.parameter_count == expected
    assert ckpt.nbytes == expected * 2
    assert ckpt.local_path == tiny_model


def test_sharded_index(tiny_model, tiny_model_sharded):
    single = read_checkpoint(tiny_model)
    sharded = read_checkpoint(tiny_model_sharded)
    assert sharded.parameter_count == single.parameter_count
    assert sharded.nbytes == single.nbytes
    assert {t.name for t in sharded.tensors} == {t.name for t in single.tensors}


def test_duplicate_tensor_across_shards(tiny_model_sharded, tmp_path):
    import shutil

    dest = tmp_path / "dup"
    shutil.copytree(tiny_model_sharded, dest)
    # make shard 2 also contain a tensor that shard 1 has
    header1 = read_header(dest / "model-00001-of-00002.safetensors")
    name = next(iter(header1))
    header2 = read_header(dest / "model-00002-of-00002.safetensors")
    header2[name] = header1[name]
    _write_st(dest / "model-00002-of-00002.safetensors", header2)
    with pytest.raises(CheckpointError, match="appears in both"):
        read_checkpoint(dest)


def test_missing_config(model_copy):
    (model_copy / "config.json").unlink()
    with pytest.raises(CheckpointError, match=r"config\.json"):
        read_checkpoint(model_copy)


def test_invalid_config_json(model_copy):
    (model_copy / "config.json").write_text("{not json")
    with pytest.raises(CheckpointError, match="not valid JSON"):
        read_checkpoint(model_copy)


def test_no_weight_files(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(CheckpointError, match="No model"):
        read_checkpoint(tmp_path)


def test_index_listing_missing_file(tiny_model_sharded, tmp_path):
    import shutil

    dest = tmp_path / "missing"
    shutil.copytree(tiny_model_sharded, dest)
    (dest / "model-00002-of-00002.safetensors").unlink()
    with pytest.raises(CheckpointError, match="missing"):
        read_checkpoint(dest)


def test_invalid_index(model_copy):
    (model_copy / "model.safetensors.index.json").write_text("{}")
    with pytest.raises(CheckpointError, match="not a valid safetensors index"):
        read_checkpoint(model_copy)


@pytest.mark.parametrize(
    "content, match",
    [
        (b"abc", "too short"),
        (struct.pack("<Q", 10**12) + b"x", "implausible"),
        (struct.pack("<Q", 100) + b"{}", "truncated"),
        (struct.pack("<Q", 5) + b"xxxxx", "malformed"),
        (b"\xff" * 64, "implausible"),
    ],
)
def test_bad_safetensors_file(model_copy, content, match):
    (model_copy / "model.safetensors").write_bytes(content)
    with pytest.raises(CheckpointError, match=match):
        read_checkpoint(model_copy)


def test_path_is_a_file(tiny_model):
    with pytest.raises(CheckpointError, match="not a directory"):
        read_checkpoint(tiny_model / "config.json")


@pytest.mark.parametrize("source", ["definitely-not-here", "/no/such/dir", "a/b/c"])
def test_neither_dir_nor_repo_id(source):
    with pytest.raises(CheckpointError, match="neither a local directory"):
        read_checkpoint(source)


def test_metadata_is_ignored_and_non_float_not_counted_for_dtype(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "x"}))
    header = {
        "__metadata__": {"format": "pt"},
        "a": {"dtype": "I64", "shape": [100], "data_offsets": [0, 800]},
        "b": {"dtype": "F16", "shape": [2, 3], "data_offsets": [800, 812]},
    }
    _write_st(tmp_path / "model.safetensors", header)
    ckpt = read_checkpoint(tmp_path)
    assert ckpt.parameter_count == 106
    assert ckpt.nbytes == 812
    assert ckpt.source_dtype == "float16"
    assert ckpt.num_layers is None


def test_no_float_tensors(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    _write_st(
        tmp_path / "model.safetensors",
        {"a": {"dtype": "I8", "shape": [4], "data_offsets": [0, 4]}},
    )
    assert read_checkpoint(tmp_path).source_dtype is None


def test_quantised_config_and_nested_layer_count(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps({"quantization_config": {}, "text_config": {"num_hidden_layers": 3}})
    )
    _write_st(
        tmp_path / "model.safetensors",
        {"a": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}},
    )
    ckpt = read_checkpoint(tmp_path)
    assert ckpt.is_quantized
    assert ckpt.num_layers == 3
