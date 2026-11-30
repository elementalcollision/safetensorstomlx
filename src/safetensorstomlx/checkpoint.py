"""Read a checkpoint's config and tensor headers without loading any weights.

A safetensors file starts with an 8-byte little-endian header length, followed by a
JSON header that lists every tensor's dtype, shape and byte range. Reading only that
header is enough to count parameters and estimate converted sizes, even for models
far larger than memory, and it works for Hugging Face Hub repos without downloading
the weights.
"""

from __future__ import annotations

import json
import re
import struct
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .errors import CheckpointError

# safetensors dtype names for floating-point tensors, mapped to the names mlx-lm uses.
FLOAT_DTYPES = {"BF16": "bfloat16", "F16": "float16", "F32": "float32", "F64": "float64"}

# A header larger than this is almost certainly not a safetensors file.
MAX_HEADER_BYTES = 100 * 1024 * 1024

_REPO_ID = re.compile(r"^[\w.-]+/[\w.-]+$")


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dtype: str  # safetensors dtype, for example "BF16"
    shape: tuple[int, ...]
    nbytes: int

    @property
    def numel(self) -> int:
        n = 1
        for dim in self.shape:
            n *= dim
        return n

    @property
    def is_float(self) -> bool:
        return self.dtype in FLOAT_DTYPES


@dataclass(frozen=True)
class Checkpoint:
    source: str
    config: dict
    tensors: tuple[TensorInfo, ...]
    local_path: Path | None = None

    @property
    def model_type(self) -> str:
        return str(self.config.get("model_type", "")).lower()

    @property
    def parameter_count(self) -> int:
        return sum(t.numel for t in self.tensors)

    @property
    def nbytes(self) -> int:
        return sum(t.nbytes for t in self.tensors)

    @property
    def source_dtype(self) -> str | None:
        """The floating-point dtype that holds the most parameters, in mlx-lm's naming."""
        counts: Counter[str] = Counter()
        for t in self.tensors:
            if t.is_float:
                counts[t.dtype] += t.numel
        if not counts:
            return None
        return FLOAT_DTYPES[counts.most_common(1)[0][0]]

    @property
    def num_layers(self) -> int | None:
        for cfg in (self.config, self.config.get("text_config") or {}):
            n = cfg.get("num_hidden_layers")
            if isinstance(n, int):
                return n
        return None

    @property
    def is_quantized(self) -> bool:
        return "quantization" in self.config or "quantization_config" in self.config


def read_checkpoint(source: str | Path, revision: str | None = None) -> Checkpoint:
    """Read a local model directory, or a Hugging Face Hub repo id such as ``owner/name``."""
    path = Path(source).expanduser()
    if path.exists():
        if not path.is_dir():
            raise CheckpointError(f"{path} is not a directory. Pass the model's directory.")
        return _read_local(path)
    if isinstance(source, str) and _REPO_ID.match(source):
        return _read_remote(source, revision)
    raise CheckpointError(
        f"{source} is neither a local directory nor a Hugging Face repo id (owner/name)."
    )


def weight_files(path: Path) -> list[Path]:
    """The safetensors files that make up the model, using the index when there is one."""
    index = path / "model.safetensors.index.json"
    if index.exists():
        try:
            weight_map = json.loads(index.read_text())["weight_map"]
        except (json.JSONDecodeError, KeyError) as e:
            raise CheckpointError(f"{index} is not a valid safetensors index: {e}") from e
        files = sorted({path / name for name in weight_map.values()})
        missing = [f.name for f in files if not f.exists()]
        if missing:
            raise CheckpointError(
                f"The index in {path} lists files that are missing: {', '.join(missing)}"
            )
        return files
    files = sorted(path.glob("model*.safetensors"))
    if not files:
        raise CheckpointError(f"No model*.safetensors files found in {path}.")
    return files


def read_header(file: Path) -> dict:
    """Return the tensor entries of one safetensors file's JSON header."""
    with file.open("rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise CheckpointError(f"{file} is too short to be a safetensors file.")
        (length,) = struct.unpack("<Q", raw)
        if length > MAX_HEADER_BYTES:
            raise CheckpointError(f"{file} has an implausible header size ({length} bytes).")
        header_bytes = f.read(length)
    if len(header_bytes) != length:
        raise CheckpointError(f"{file} is truncated: its header is incomplete.")
    try:
        header = json.loads(header_bytes)
    except json.JSONDecodeError as e:
        raise CheckpointError(f"{file} has a malformed header: {e}") from e
    header.pop("__metadata__", None)
    return header


def _tensors(entries: dict, file_name: str, seen: dict[str, str]) -> list[TensorInfo]:
    tensors = []
    for name, entry in entries.items():
        if name in seen:
            raise CheckpointError(f"Tensor {name!r} appears in both {seen[name]} and {file_name}.")
        seen[name] = file_name
        start, end = entry["data_offsets"]
        tensors.append(TensorInfo(name, entry["dtype"], tuple(entry["shape"]), end - start))
    return tensors


def _load_config(config_path: Path) -> dict:
    try:
        return json.loads(config_path.read_text())
    except json.JSONDecodeError as e:
        raise CheckpointError(f"{config_path} is not valid JSON: {e}") from e


def _read_local(path: Path) -> Checkpoint:
    config_path = path / "config.json"
    if not config_path.exists():
        raise CheckpointError(f"No config.json in {path}.")
    config = _load_config(config_path)
    tensors: list[TensorInfo] = []
    seen: dict[str, str] = {}
    for file in weight_files(path):
        tensors.extend(_tensors(read_header(file), file.name, seen))
    return Checkpoint(str(path), config, tuple(tensors), local_path=path)


def _read_remote(repo_id: str, revision: str | None) -> Checkpoint:
    from huggingface_hub import get_safetensors_metadata, hf_hub_download

    try:
        config = _load_config(Path(hf_hub_download(repo_id, "config.json", revision=revision)))
        metadata = get_safetensors_metadata(repo_id, revision=revision)
    except CheckpointError:
        raise
    except Exception as e:  # network, auth and not-found errors all arrive here
        raise CheckpointError(f"Could not read {repo_id} from the Hugging Face Hub: {e}") from e

    tensors: list[TensorInfo] = []
    seen: dict[str, str] = {}
    for file_name, file_meta in sorted(metadata.files_metadata.items()):
        entries = {
            name: {"dtype": t.dtype, "shape": t.shape, "data_offsets": t.data_offsets}
            for name, t in file_meta.tensors.items()
        }
        tensors.extend(_tensors(entries, file_name, seen))
    return Checkpoint(repo_id, config, tuple(tensors), local_path=None)
