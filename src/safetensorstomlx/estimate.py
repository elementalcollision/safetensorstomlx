"""Estimate converted sizes and check them against this Mac's memory and disk.

There are two estimators:

* ``estimate_exact`` builds the model with mlx-lm *lazily*, applies the same dtype cast
  and quantisation that a conversion would, and adds up the resulting array sizes.
  MLX arrays know their shape and dtype before they are evaluated, so no weights are
  read and memory use stays near zero. The result matches the converted weights
  byte for byte. It needs a local checkpoint whose model type mlx-lm supports.
* ``estimate_from_headers`` works from safetensors headers alone, so it also covers
  Hub repos (nothing is downloaded), mlx-vlm models and unsupported model types. It
  approximates which tensors get quantised.
"""

from __future__ import annotations

import contextlib
import io
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from .checkpoint import Checkpoint, TensorInfo
from .presets import Preset

CONVERSION_DTYPES = ("float16", "bfloat16", "float32")
DTYPE_BYTES = {"float16": 2, "bfloat16": 2, "float32": 4}

# Share of the recommended working set the weights may take and still "fit": the rest
# is left for the KV cache, activations and the rest of the system.
FIT_HEADROOM = 0.8

# Name fragments of tensors that mlx-lm drops when it keeps only a model's text part.
NON_TEXT_FRAGMENTS = ("vision", "visual", "audio", "multi_modal_projector", "mm_projector")

# Name fragments of weights that are not quantised (norms, convolutions, patch embeddings).
UNQUANTISED_FRAGMENTS = ("norm", "conv", "patch_embed")


@dataclass(frozen=True)
class SizeEstimate:
    preset: str
    nbytes: int
    parameters: int
    exact: bool

    @property
    def bits_per_weight(self) -> float:
        return self.nbytes * 8 / self.parameters if self.parameters else 0.0


@dataclass(frozen=True)
class FitCheck:
    verdict: str  # "fits", "tight" or "too big"
    nbytes: int
    budget: int

    @property
    def ratio(self) -> float:
        return self.nbytes / self.budget if self.budget else float("inf")


def resolve_dtype(requested: str | None, checkpoint: Checkpoint) -> str | None:
    """The dtype a conversion will use: the requested one, else the source's own."""
    if requested is not None:
        if requested not in CONVERSION_DTYPES:
            raise ValueError(f"dtype must be one of {', '.join(CONVERSION_DTYPES)}")
        return requested
    source = checkpoint.source_dtype
    return source if source in CONVERSION_DTYPES else None


def estimate_exact(
    path: Path, preset: Preset, dtype: str | None, *, trust_remote_code: bool = False
) -> SizeEstimate:
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_map_with_path
    from mlx_lm.convert import mixed_quant_predicate_builder
    from mlx_lm.utils import get_total_parameters, load_model, quantize_model

    model, config = load_model(Path(path), lazy=True, trust_remote_code=trust_remote_code)

    if dtype is not None:  # the same cast mlx_lm.convert applies
        target = getattr(mx, dtype)
        cast_predicate = getattr(model, "cast_predicate", lambda _: True)

        def set_dtype(key, value):
            if cast_predicate(key) and mx.issubdtype(value.dtype, mx.floating):
                return value.astype(target)
            return value

        model.update(tree_map_with_path(set_dtype, model.parameters()))

    if preset.quantize:
        predicate = None
        if preset.recipe:
            predicate = mixed_quant_predicate_builder(preset.recipe, model, preset.group_size)
        with contextlib.redirect_stdout(io.StringIO()):  # quantize_model prints a summary
            quantize_model(
                model,
                config,
                preset.group_size,
                preset.bits,
                mode=preset.mode,
                quant_predicate=predicate,
            )

    nbytes = sum(v.nbytes for _, v in tree_flatten(model.parameters()))
    return SizeEstimate(preset.name, nbytes, get_total_parameters(model), exact=True)


def estimate_from_headers(
    checkpoint: Checkpoint,
    preset: Preset,
    dtype: str | None,
    *,
    text_only: bool = False,
    high_bit_embeddings: bool = False,
) -> SizeEstimate:
    """``high_bit_embeddings``: mlx-vlm's mixed recipes give the token embedding the
    higher bit width, where mlx-lm's give it the lower one."""
    target_bytes = DTYPE_BYTES.get(dtype or "")
    scale_bytes = target_bytes or 2
    total = 0.0
    parameters = 0
    for tensor in checkpoint.tensors:
        if text_only and any(f in tensor.name for f in NON_TEXT_FRAGMENTS):
            continue
        parameters += tensor.numel
        if preset.quantize and _quantisable(tensor, preset.group_size):
            bits = _bits_for(tensor.name, preset, checkpoint.num_layers, high_bit_embeddings)
            groups = tensor.numel / preset.group_size
            # affine stores a scale and a bias per group in the model dtype; the
            # microscaling formats store one 8-bit scale per group.
            overhead = groups * 2 * scale_bytes if preset.mode == "affine" else groups
            total += tensor.numel * bits / 8 + overhead
        elif tensor.is_float and target_bytes:
            total += tensor.numel * target_bytes
        else:
            total += tensor.nbytes
    return SizeEstimate(preset.name, round(total), parameters, exact=False)


def _quantisable(tensor: TensorInfo, group_size: int | None) -> bool:
    return (
        tensor.is_float
        and group_size is not None
        and tensor.name.endswith(".weight")
        and len(tensor.shape) in (2, 3)  # linear and embedding weights, and stacked experts
        and tensor.shape[-1] % group_size == 0
        and not any(f in tensor.name for f in UNQUANTISED_FRAGMENTS)
    )


_LAYER_INDEX = re.compile(r"\.layers\.(\d+)\.")


_VALUE_PROJECTIONS = ("v_proj", "v_a_proj", "v_b_proj")


def _bits_for(
    name: str, preset: Preset, num_layers: int | None, high_bit_embeddings: bool = False
) -> int:
    """Bit width for one tensor, following the mixed-precision rule of mlx-lm or mlx-vlm."""
    if preset.recipe_bits is None:
        return preset.bits
    low, high = preset.recipe_bits
    if "lm_head" in name or (high_bit_embeddings and "embed_tokens" in name):
        return high
    match = _LAYER_INDEX.search(name)
    index = int(match.group(1)) if match else 0
    n = num_layers or 0
    more_bits = n > 0 and (index < n // 8 or index >= 7 * n // 8 or (index - n // 8) % 3 == 2)
    if more_bits and ("down_proj" in name or any(v in name for v in _VALUE_PROJECTIONS)):
        return high
    return low


def memory_budget() -> tuple[int, int]:
    """(recommended working set, total memory) in bytes.

    The GPU is asked directly, whatever the default device is: the CPU device reports no
    memory figures. Without Metal, three quarters of system memory stands in for the
    working set.
    """
    import mlx.core as mx

    info = mx.device_info(mx.gpu) if mx.metal.is_available() else {}
    total = int(info.get("memory_size", 0)) or _system_memory()
    budget = int(info.get("max_recommended_working_set_size", 0)) or total * 3 // 4
    return budget, total


def _system_memory() -> int:
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


def check_fit(nbytes: int, budget: int | None = None) -> FitCheck:
    if budget is None:
        budget, _ = memory_budget()
    if nbytes <= budget * FIT_HEADROOM:
        verdict = "fits"
    elif nbytes <= budget:
        verdict = "tight"
    else:
        verdict = "too big"
    return FitCheck(verdict, nbytes, budget)


def free_disk_bytes(path: Path) -> int:
    """Free space on the volume that holds ``path``, or would hold it once created."""
    probe = Path(path).resolve()
    while not probe.exists():
        probe = probe.parent
    return shutil.disk_usage(probe).free
